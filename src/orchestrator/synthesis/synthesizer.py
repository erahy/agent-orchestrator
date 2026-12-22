"""Final synthesizer: combines accepted results into one answer and reports what is unresolved.

The synthesizer runs once, when the scheduler finds nothing left to dispatch. It splits the run's
tasks into:

- **accepted**: ``succeeded`` and the judge accepted the latest attempt. Only these results are
  given to the model to combine.
- **unreviewed**: ``succeeded`` but the judge's review failed. The result is kept in state but is
  not used in the answer.
- **abandoned**: the retry budget ran out; the issue carries the last failure or rejection. A task
  the planner reassigned is not an issue itself: its replacement now stands for that part of the
  objective and is reported on its own (accepted, or as an issue). The report still lists every
  reassignment, accepted or failed, in ``FinalReport.reassignments``.
- **blocked**: never ran because an upstream task was abandoned.

The model returns a :class:`SynthesisOutput` (summary, how each accepted result was used, its own
limitations). The orchestrator then builds the :class:`FinalReport` and appends the unresolved
issues above itself, so a model that leaves them out cannot hide them. When there is no plan or
no accepted result, the model is not called. A failed call (exception, timeout, invalid output, or
a contribution naming a task that was not accepted) is recorded as a ``synthesis_failed`` trace
event and the model is asked again, up to ``max_attempts`` calls in total; unusable output is sent
back with the reasons. If no attempt succeeds, the report has no summary and the failure is one
more unresolved issue; the node never raises for model errors.
"""

import asyncio
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypedDict

from pydantic import JsonValue

from orchestrator.observability import log_context
from orchestrator.planning.dependencies import blocked_tasks
from orchestrator.planning.reassignment import abandon_reason, reassigned_to
from orchestrator.providers.base import InvalidModelOutputError, Message, Role, StructuredModel
from orchestrator.schema import (
    FailureKind,
    FinalReport,
    IssueKind,
    Plan,
    RunOutcome,
    SynthesisOutput,
    TaskStatus,
    TraceEvent,
    UnresolvedIssue,
    Verdict,
    WorkerResult,
)
from orchestrator.state import OrchestratorState

NODE_NAME = "synthesizer"

SYNTHESIZER_SYSTEM_PROMPT = """\
You are the synthesizer in a multi-agent system. Combine the accepted task results into one \
answer to the objective.

Rules:
- Use only the accepted results you are given; do not invent facts they do not contain.
- In contributions, say for each result you used what it contributed (task ids as given).
- The unresolved items are reported to the user separately. Do not hide them: if they leave \
the objective partly unmet, say so in the summary.
- In limitations, list conflicts between results, gaps, or doubts about the combined answer.
"""

logger = logging.getLogger(__name__)


class SynthesizerUpdate(TypedDict):
    final_report: FinalReport
    trace: list[TraceEvent]


@dataclass(frozen=True)
class _FailedAttempt:
    attempt: int
    kind: FailureKind
    error_type: str
    message: str

    def trace_detail(self) -> dict[str, JsonValue]:
        return {
            "attempt": self.attempt,
            "kind": self.kind.value,
            "error_type": self.error_type,
            "message": self.message,
        }


def accepted_results(state: OrchestratorState) -> list[WorkerResult]:
    """Latest results the judge accepted, in plan order."""
    plan = state.get("plan")
    if plan is None:
        return []
    statuses = state.get("task_status", {})
    results = state.get("results", {})
    verdicts = state.get("verdicts", {})
    accepted: list[WorkerResult] = []
    for task in plan.tasks:
        result = results.get(task.id)
        verdict = verdicts.get(task.id)
        if (
            statuses.get(task.id) is TaskStatus.SUCCEEDED
            and result is not None
            and verdict is not None
            and verdict.attempt == result.attempt
            and verdict.decision is Verdict.ACCEPT
        ):
            accepted.append(result)
    return accepted


def task_issues(state: OrchestratorState) -> list[UnresolvedIssue]:
    """Issues the orchestrator can determine without a model, in plan order per task."""
    plan = state.get("plan")
    if plan is None:
        failures = state.get("planner_failures", ())
        detail = (
            f"no valid plan after {len(failures)} attempt(s); last: "
            f"{failures[-1].kind.value}: {failures[-1].message}"
            if failures
            else "no plan was produced"
        )
        return [UnresolvedIssue(kind=IssueKind.PLANNING_FAILED, detail=detail)]

    statuses = state.get("task_status", {})
    accepted = {result.task_id for result in accepted_results(state)}
    replaced = reassigned_to(state.get("reassignments", ()))
    blocked = blocked_tasks(plan, statuses)
    issues: list[UnresolvedIssue] = []
    for task in plan.tasks:
        status = statuses.get(task.id)
        if task.id in accepted or (status is TaskStatus.ABANDONED and task.id in replaced):
            continue
        if status is TaskStatus.SUCCEEDED:
            issues.append(
                UnresolvedIssue(
                    kind=IssueKind.UNREVIEWED,
                    task_id=task.id,
                    detail="the judge could not review the result; it was left out of the answer",
                )
            )
        elif status is TaskStatus.ABANDONED:
            issues.append(
                UnresolvedIssue(
                    kind=IssueKind.ABANDONED,
                    task_id=task.id,
                    detail=abandon_reason(state, task.id),
                )
            )
        elif task.id in blocked:
            issues.append(
                UnresolvedIssue(
                    kind=IssueKind.BLOCKED,
                    task_id=task.id,
                    detail=f"not run: depends on abandoned {', '.join(blocked[task.id])}",
                )
            )
        else:
            issues.append(
                UnresolvedIssue(
                    kind=IssueKind.NOT_FINISHED,
                    task_id=task.id,
                    detail=f"run ended with the task {status.value if status else 'pending'}",
                )
            )
    return issues


def synthesizer_messages(
    plan: Plan, accepted: list[WorkerResult], issues: list[UnresolvedIssue]
) -> list[Message]:
    titles = {task.id: task.title for task in plan.tasks}
    blocks = []
    for result in accepted:
        output = json.dumps(
            result.model_dump(mode="json", include={"summary", "data"}), indent=2, sort_keys=True
        )
        blocks.append(f"[{result.task_id}] {titles[result.task_id]}\n{output}")
    unresolved = "\n".join(
        f"- {issue.kind.value}{f' [{issue.task_id}]' if issue.task_id else ''}: {issue.detail}"
        for issue in issues
    )
    content = (
        f"Objective:\n{plan.objective}\n\n"
        f"Accepted results:\n{chr(10).join(blocks)}\n\n"
        f"Unresolved:\n{unresolved or 'none'}"
    )
    return [
        Message(role=Role.SYSTEM, content=SYNTHESIZER_SYSTEM_PROMPT),
        Message(role=Role.USER, content=content),
    ]


async def synthesize(
    state: OrchestratorState,
    *,
    model: StructuredModel,
    max_attempts: int,
    timeout_seconds: float,
) -> SynthesizerUpdate:
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be at least 1, got {max_attempts}")
    if timeout_seconds <= 0:
        raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}")
    plan = state.get("plan")
    accepted = accepted_results(state)
    issues = task_issues(state)
    accepted_ids = tuple(result.task_id for result in accepted)
    reassignments = tuple(state.get("reassignments", ()))

    if plan is None or not accepted:
        report = FinalReport(
            objective=state["objective"],
            outcome=RunOutcome.FAILED,
            accepted=accepted_ids,
            unresolved=tuple(issues),
            reassignments=reassignments,
        )
        return _update(report, model_called=False)

    output, failures = await _request_synthesis(
        synthesizer_messages(plan, accepted, issues),
        accepted_ids,
        model=model,
        max_attempts=max_attempts,
        timeout_seconds=timeout_seconds,
    )
    trace = [
        TraceEvent(node=NODE_NAME, event="synthesis_failed", detail=failure.trace_detail())
        for failure in failures
    ]

    if output is None:
        issues = [*issues, _synthesis_issue(failures)]
        logger.error("synthesis failed after %d attempt(s)", len(failures))
        report = FinalReport(
            objective=plan.objective,
            outcome=RunOutcome.PARTIAL,
            accepted=accepted_ids,
            unresolved=tuple(issues),
            reassignments=reassignments,
        )
        return _update(report, model_called=True, trace=trace)

    noted = [
        UnresolvedIssue(kind=IssueKind.MODEL_NOTED, detail=text) for text in output.limitations
    ]
    all_issues = (*issues, *noted)
    report = FinalReport(
        objective=plan.objective,
        outcome=RunOutcome.PARTIAL if all_issues else RunOutcome.COMPLETE,
        summary=output.summary,
        accepted=accepted_ids,
        contributions=output.contributions,
        unresolved=all_issues,
        reassignments=reassignments,
    )
    return _update(report, model_called=True, trace=trace)


async def _request_synthesis(
    messages: list[Message],
    accepted_ids: Sequence[str],
    *,
    model: StructuredModel,
    max_attempts: int,
    timeout_seconds: float,
) -> tuple[SynthesisOutput | None, list[_FailedAttempt]]:
    """The first usable output, if any, and the attempts that failed before it."""
    failures: list[_FailedAttempt] = []
    for attempt in range(1, max_attempts + 1):
        feedback: list[Message] = []
        deadline = asyncio.timeout(timeout_seconds)
        try:
            async with deadline:
                output = await model.generate(messages, SynthesisOutput)
            _check_contributions(output, accepted_ids)
            return output, failures
        except InvalidModelOutputError as error:
            kind, message = FailureKind.INVALID_OUTPUT, str(error)
            error_type = type(error).__name__
            feedback = _rejection_feedback(error)
        except Exception as error:
            # A TimeoutError raised by the provider itself is an exception, not our deadline.
            expired = isinstance(error, TimeoutError) and deadline.expired()
            kind = FailureKind.TIMEOUT if expired else FailureKind.EXCEPTION
            message = f"no synthesis within {timeout_seconds:g}s" if expired else str(error)
            error_type = type(error).__name__
        failures.append(_FailedAttempt(attempt, kind, error_type, message))
        logger.warning(
            "synthesis attempt %d/%d failed (%s, %s): %s",
            attempt,
            max_attempts,
            kind,
            error_type,
            message,
        )
        messages = [*messages, *feedback]
    return None, failures


def _check_contributions(output: SynthesisOutput, accepted_ids: Sequence[str]) -> None:
    unknown = [c.task_id for c in output.contributions if c.task_id not in accepted_ids]
    if unknown:
        raise InvalidModelOutputError(
            "SynthesisOutput",
            output.model_dump_json(),
            [f"contributions name tasks that were not accepted: {', '.join(unknown)}"],
        )


def _rejection_feedback(error: InvalidModelOutputError) -> list[Message]:
    problems = "\n".join(f"- {detail}" for detail in error.errors) or f"- {error}"
    return [
        Message(role=Role.ASSISTANT, content=error.raw_output),
        Message(
            role=Role.USER,
            content=f"That answer was rejected:\n{problems}\nReturn a corrected answer.",
        ),
    ]


class SynthesizerNode:
    """LangGraph node: builds the run's :class:`FinalReport` once the scheduler is done."""

    def __init__(
        self, model: StructuredModel, *, max_attempts: int, timeout_seconds: float
    ) -> None:
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be at least 1, got {max_attempts}")
        if timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}")
        self.model = model
        self.max_attempts = max_attempts
        self.timeout_seconds = timeout_seconds

    async def __call__(self, state: OrchestratorState) -> SynthesizerUpdate:
        with log_context(node=NODE_NAME):
            return await synthesize(
                state,
                model=self.model,
                max_attempts=self.max_attempts,
                timeout_seconds=self.timeout_seconds,
            )


def _synthesis_issue(failures: Sequence[_FailedAttempt]) -> UnresolvedIssue:
    last = failures[-1]
    return UnresolvedIssue(
        kind=IssueKind.SYNTHESIS_FAILED,
        detail=(
            f"no usable synthesis after {len(failures)} attempt(s); last: "
            f"{last.kind.value}: {last.error_type}: {last.message}"
        ),
    )


def _update(
    report: FinalReport, *, model_called: bool, trace: Sequence[TraceEvent] = ()
) -> SynthesizerUpdate:
    detail: dict[str, JsonValue] = {
        "outcome": report.outcome.value,
        "model_called": model_called,
        "accepted": list[JsonValue](report.accepted),
        "unresolved": [
            {"kind": issue.kind.value, "task_id": issue.task_id} for issue in report.unresolved
        ],
        "reassigned": {
            r.abandoned_id: r.replacement_id for r in report.reassignments if r.accepted
        },
    }
    logger.info(
        "run %s: %d accepted, %d unresolved",
        report.outcome,
        len(report.accepted),
        len(report.unresolved),
    )
    return SynthesizerUpdate(
        final_report=report,
        trace=[*trace, TraceEvent(node=NODE_NAME, event="run_synthesized", detail=detail)],
    )
