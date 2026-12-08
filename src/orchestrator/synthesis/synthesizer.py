"""Final synthesizer: combines accepted results into one answer and reports what is unresolved.

The synthesizer runs once, when the scheduler finds nothing left to dispatch. It splits the run's
tasks into:

- **accepted**: ``succeeded`` and the judge accepted the latest attempt. Only these results are
  given to the model to combine.
- **unreviewed**: ``succeeded`` but the judge's review failed. The result is kept in state but is
  not used in the answer.
- **abandoned**: the retry budget ran out; the issue carries the last failure or rejection.
- **blocked**: never ran because an upstream task was abandoned.

The model returns a :class:`SynthesisOutput` (summary, how each accepted result was used, its own
limitations). The orchestrator then builds the :class:`FinalReport` and appends the unresolved
issues above itself, so a model that leaves them out cannot hide them. When there is no plan or
no accepted result, the model is not called. When the call fails (exception, timeout, invalid
output, or a contribution naming a task that was not accepted), the report has no summary and
the failure is one more unresolved issue; the node never raises for model errors.
"""

import asyncio
import json
import logging
from typing import TypedDict

from pydantic import JsonValue, ValidationError

from orchestrator.planning.dependencies import blocked_tasks
from orchestrator.providers.base import InvalidModelOutputError, Message, Role, StructuredModel
from orchestrator.schema import (
    FinalReport,
    IssueKind,
    JudgeVerdict,
    Plan,
    RunOutcome,
    SynthesisOutput,
    TaskFailure,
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
    blocked = blocked_tasks(plan, statuses)
    issues: list[UnresolvedIssue] = []
    for task in plan.tasks:
        status = statuses.get(task.id)
        if task.id in accepted:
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
                    detail=_abandon_reason(state, task.id),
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
    state: OrchestratorState, *, model: StructuredModel, timeout_seconds: float
) -> SynthesizerUpdate:
    if timeout_seconds <= 0:
        raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}")
    plan = state.get("plan")
    accepted = accepted_results(state)
    issues = task_issues(state)
    accepted_ids = tuple(result.task_id for result in accepted)

    if plan is None or not accepted:
        report = FinalReport(
            objective=state["objective"],
            outcome=RunOutcome.FAILED,
            accepted=accepted_ids,
            unresolved=tuple(issues),
        )
        return _update(report, model_called=False)

    output: SynthesisOutput | None = None
    deadline = asyncio.timeout(timeout_seconds)
    try:
        async with deadline:
            output = await model.generate(
                synthesizer_messages(plan, accepted, issues), SynthesisOutput
            )
        unknown = [c.task_id for c in output.contributions if c.task_id not in accepted_ids]
        if unknown:
            raise InvalidModelOutputError(
                "SynthesisOutput",
                output.model_dump_json(),
                [f"contributions name tasks that were not accepted: {', '.join(unknown)}"],
            )
    except TimeoutError as error:
        message = (
            f"timeout: no synthesis within {timeout_seconds:g}s"
            if deadline.expired()
            else f"exception: TimeoutError: {error}"
        )
        output, issues = None, [*issues, _synthesis_failure(message)]
    except (InvalidModelOutputError, ValidationError) as error:
        output = None
        issues = [*issues, _synthesis_failure(f"invalid_output: {type(error).__name__}: {error}")]
    except Exception as error:
        output = None
        issues = [*issues, _synthesis_failure(f"exception: {type(error).__name__}: {error}")]

    if output is None:
        logger.warning("synthesis failed: %s", issues[-1].detail)
        report = FinalReport(
            objective=plan.objective,
            outcome=RunOutcome.PARTIAL,
            accepted=accepted_ids,
            unresolved=tuple(issues),
        )
        return _update(report, model_called=True)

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
    )
    return _update(report, model_called=True)


class SynthesizerNode:
    """LangGraph node: builds the run's :class:`FinalReport` once the scheduler is done."""

    def __init__(self, model: StructuredModel, *, timeout_seconds: float) -> None:
        if timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}")
        self.model = model
        self.timeout_seconds = timeout_seconds

    async def __call__(self, state: OrchestratorState) -> SynthesizerUpdate:
        return await synthesize(state, model=self.model, timeout_seconds=self.timeout_seconds)


def _abandon_reason(state: OrchestratorState, task_id: str) -> str:
    """The cause of the task's last unsuccessful attempt: a failure or the judge's rejection."""
    failures = [f for f in state.get("task_failures", ()) if f.task_id == task_id]
    last_failure: TaskFailure | None = max(failures, key=lambda f: f.attempt, default=None)
    verdict: JudgeVerdict | None = state.get("verdicts", {}).get(task_id)
    if (
        verdict is not None
        and verdict.decision is not Verdict.ACCEPT
        and (last_failure is None or verdict.attempt > last_failure.attempt)
    ):
        return (
            f"attempt {verdict.attempt} rejected by the judge ({verdict.decision.value}): "
            f"{'; '.join(verdict.reasons)}"
        )
    if last_failure is not None:
        return (
            f"attempt {last_failure.attempt} failed ({last_failure.kind.value}, "
            f"{last_failure.error_type}): {last_failure.message}"
        )
    return "abandoned without a recorded failure or rejection"


def _synthesis_failure(detail: str) -> UnresolvedIssue:
    return UnresolvedIssue(kind=IssueKind.SYNTHESIS_FAILED, detail=detail)


def _update(report: FinalReport, *, model_called: bool) -> SynthesizerUpdate:
    detail: dict[str, JsonValue] = {
        "outcome": report.outcome.value,
        "model_called": model_called,
        "accepted": list[JsonValue](report.accepted),
        "unresolved": [
            {"kind": issue.kind.value, "task_id": issue.task_id} for issue in report.unresolved
        ],
    }
    logger.info(
        "run %s: %d accepted, %d unresolved",
        report.outcome,
        len(report.accepted),
        len(report.unresolved),
    )
    return SynthesizerUpdate(
        final_report=report,
        trace=[TraceEvent(node=NODE_NAME, event="run_synthesized", detail=detail)],
    )
