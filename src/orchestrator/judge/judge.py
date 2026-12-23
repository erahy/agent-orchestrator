"""Judge agent: reviews each new worker result and decides accept, revise or retry.

The judge node runs once after every worker superstep (a plain edge from the worker node), so it
sees every result that step produced. It reviews each result that is ``succeeded`` and has no
verdict for its attempt yet, all reviews running concurrently, each call under its own timeout.

The judge only records verdicts. It never changes a task's status: the scheduler, which runs next,
turns a ``revise`` or ``retry`` verdict into another attempt or abandons the task when its retry
budget is spent. Keeping that decision in one place means worker failures and rejected results go
through the same retry policy.

If the review itself fails (provider error, timeout, or a response that is not a valid
:class:`JudgeOutput`), the judge is asked again, up to ``max_attempts`` calls per result. When the
last one fails too, the result is kept and recorded as a :class:`ReviewFailure`; the task stays
``succeeded`` but is reported as unreviewed. The reasoning is in
docs/adr/0003-judge-and-retries.md.
"""

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import TypedDict

from pydantic import JsonValue, ValidationError

from orchestrator.observability import log_context
from orchestrator.providers.base import InvalidModelOutputError, Message, Role, StructuredModel
from orchestrator.schema import (
    FailureKind,
    JudgeOutput,
    JudgeVerdict,
    Plan,
    ReviewFailure,
    Task,
    TaskStatus,
    TraceEvent,
    Verdict,
    WorkerResult,
)
from orchestrator.state import OrchestratorState
from orchestrator.workers.worker import TASK_ID_PREFIX

NODE_NAME = "judge"

JUDGE_SYSTEM_PROMPT = """\
You are the reviewer in a multi-agent system. You judge one worker's result for one task.

Check that the result is correct, complete, consistent with the task's instructions and useful \
to the tasks that depend on it. Then decide:
- accept: the result can be used as it is.
- revise: the result has specific problems the worker can fix; list each one in reasons.
- retry: the attempt looks broken in a way feedback will not fix (truncated, garbled, \
unrelated to the task); say why in reasons.
"""

logger = logging.getLogger(__name__)


class JudgeUpdate(TypedDict):
    verdicts: dict[str, JudgeVerdict]
    review_failures: list[ReviewFailure]
    trace: list[TraceEvent]


@dataclass(frozen=True)
class Review:
    """How the review of one worker result ended."""

    outcome: JudgeVerdict | ReviewFailure
    failures: tuple[ReviewFailure, ...] = ()
    """Every failed call, in order; the last one is ``outcome`` when no call gave a verdict."""


def judge_messages(plan: Plan, task: Task, result: WorkerResult) -> list[Message]:
    output = json.dumps(
        result.model_dump(mode="json", include={"summary", "data"}), indent=2, sort_keys=True
    )
    dependents = [other.id for other in plan.tasks if task.id in other.depends_on]
    content = (
        f"{TASK_ID_PREFIX}{task.id}\n"
        f"Title: {task.title}\n"
        f"Attempt: {result.attempt}\n\n"
        f"Objective of the whole run:\n{plan.objective}\n\n"
        f"Instructions:\n{task.instructions}\n\n"
        f"Tasks that depend on this result: {', '.join(dependents) or 'none'}\n\n"
        f"Worker result:\n{output}"
    )
    return [
        Message(role=Role.SYSTEM, content=JUDGE_SYSTEM_PROMPT),
        Message(role=Role.USER, content=content),
    ]


def results_to_review(state: OrchestratorState) -> list[WorkerResult]:
    """Latest results of ``succeeded`` tasks that have neither a verdict nor a failed review for
    that attempt, in plan order."""
    plan = state.get("plan")
    if plan is None:
        return []
    statuses = state.get("task_status", {})
    results = state.get("results", {})
    verdicts = state.get("verdicts", {})
    failed = {(f.task_id, f.attempt) for f in state.get("review_failures", ())}
    pending: list[WorkerResult] = []
    for task in plan.tasks:
        result = results.get(task.id)
        if statuses.get(task.id) is not TaskStatus.SUCCEEDED or result is None:
            continue
        verdict = verdicts.get(task.id)
        if verdict is not None and verdict.attempt >= result.attempt:
            continue
        if (task.id, result.attempt) in failed:
            continue
        pending.append(result)
    return pending


async def review_result(
    plan: Plan,
    result: WorkerResult,
    *,
    model: StructuredModel,
    max_attempts: int,
    timeout_seconds: float,
) -> Review:
    """Ask for a verdict up to ``max_attempts`` times, each call under its own timeout.

    An invalid answer is sent back with the reasons. After an exception or a timeout there is
    nothing to correct and the same request is repeated.
    """
    task = next(task for task in plan.tasks if task.id == result.task_id)
    messages = judge_messages(plan, task, result)
    failures: list[ReviewFailure] = []
    with log_context(task_id=task.id, attempt=result.attempt):
        for review_attempt in range(1, max_attempts + 1):
            feedback: list[Message] = []
            deadline = asyncio.timeout(timeout_seconds)
            try:
                async with deadline:
                    output = await model.generate(messages, JudgeOutput)
                verdict = JudgeVerdict(
                    task_id=task.id,
                    attempt=result.attempt,
                    decision=output.decision,
                    reasons=output.reasons,
                )
                return Review(outcome=verdict, failures=tuple(failures))
            except InvalidModelOutputError as error:
                kind, message = FailureKind.INVALID_OUTPUT, str(error)
                error_type = type(error).__name__
                feedback = _rejection_feedback(error)
            except ValidationError as error:
                kind, message = FailureKind.INVALID_OUTPUT, str(error)
                error_type = type(error).__name__
            except Exception as error:
                # A TimeoutError raised by the provider itself is an exception, not our deadline.
                expired = isinstance(error, TimeoutError) and deadline.expired()
                kind = FailureKind.TIMEOUT if expired else FailureKind.EXCEPTION
                message = f"no verdict within {timeout_seconds:g}s" if expired else str(error)
                error_type = type(error).__name__
            failure = ReviewFailure(
                task_id=task.id,
                attempt=result.attempt,
                kind=kind,
                error_type=error_type,
                message=message,
            )
            logger.warning(
                "review of task %s attempt %d failed on try %d/%d (%s, %s): %s",
                task.id,
                result.attempt,
                review_attempt,
                max_attempts,
                kind,
                error_type,
                message,
            )
            failures.append(failure)
            messages = [*messages, *feedback]
    return Review(outcome=failures[-1], failures=tuple(failures))


def _rejection_feedback(error: InvalidModelOutputError) -> list[Message]:
    problems = "\n".join(f"- {detail}" for detail in error.errors) or f"- {error}"
    return [
        Message(role=Role.ASSISTANT, content=error.raw_output),
        Message(
            role=Role.USER,
            content=f"That verdict was rejected:\n{problems}\nReturn a corrected verdict.",
        ),
    ]


def _failure_events(review: Review) -> list[TraceEvent]:
    """One event per failed call: ``review_failed`` when the review ended with it, else
    ``review_attempt_failed``."""
    return [
        TraceEvent(
            node=NODE_NAME,
            event="review_failed" if failure is review.outcome else "review_attempt_failed",
            task_id=failure.task_id,
            detail={
                "attempt": failure.attempt,
                "review_attempt": review_attempt,
                "kind": failure.kind.value,
                "error_type": failure.error_type,
                "message": failure.message,
            },
        )
        for review_attempt, failure in enumerate(review.failures, start=1)
    ]


class JudgeNode:
    """LangGraph node: reviews every result the last worker step produced, concurrently."""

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

    async def __call__(self, state: OrchestratorState) -> JudgeUpdate:
        with log_context(node=NODE_NAME):
            return await self._review(state)

    async def _review(self, state: OrchestratorState) -> JudgeUpdate:
        plan = state.get("plan")
        pending = results_to_review(state)
        if plan is None or not pending:
            return JudgeUpdate(verdicts={}, review_failures=[], trace=[])

        reviews = await asyncio.gather(
            *(
                review_result(
                    plan,
                    result,
                    model=self.model,
                    max_attempts=self.max_attempts,
                    timeout_seconds=self.timeout_seconds,
                )
                for result in pending
            )
        )
        verdicts: dict[str, JudgeVerdict] = {}
        failures: list[ReviewFailure] = []
        trace: list[TraceEvent] = []
        for review in reviews:
            trace.extend(_failure_events(review))
            outcome = review.outcome
            if isinstance(outcome, ReviewFailure):
                failures.append(outcome)
                continue
            verdicts[outcome.task_id] = outcome
            with log_context(task_id=outcome.task_id, attempt=outcome.attempt):
                logger.info(
                    "task %s attempt %d: %s", outcome.task_id, outcome.attempt, outcome.decision
                )
            event = "result_accepted" if outcome.decision is Verdict.ACCEPT else "result_rejected"
            detail: dict[str, JsonValue] = {
                "attempt": outcome.attempt,
                "decision": outcome.decision.value,
                "reasons": list[JsonValue](outcome.reasons),
            }
            trace.append(
                TraceEvent(node=NODE_NAME, event=event, task_id=outcome.task_id, detail=detail)
            )
        return JudgeUpdate(verdicts=verdicts, review_failures=failures, trace=trace)
