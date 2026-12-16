"""Judge agent: reviews each new worker result and decides accept, revise or retry.

The judge node runs once after every worker superstep (a plain edge from the worker node), so it
sees every result that step produced. It reviews each result that is ``succeeded`` and has no
verdict for its attempt yet, all reviews running concurrently, each under its own timeout.

The judge only records verdicts. It never changes a task's status: the scheduler, which runs next,
turns a ``revise`` or ``retry`` verdict into another attempt or abandons the task when its retry
budget is spent. Keeping that decision in one place means worker failures and rejected results go
through the same retry policy.

If the review itself fails (provider error, timeout, or a response that is not a valid
:class:`JudgeOutput`), the result is kept and recorded as a :class:`ReviewFailure`; the task stays
``succeeded`` but is reported as unreviewed. The reasoning is in
docs/adr/0003-judge-and-retries.md.
"""

import asyncio
import json
import logging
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
    plan: Plan, result: WorkerResult, *, model: StructuredModel, timeout_seconds: float
) -> JudgeVerdict | ReviewFailure:
    task = next(task for task in plan.tasks if task.id == result.task_id)
    deadline = asyncio.timeout(timeout_seconds)
    kind: FailureKind
    try:
        with log_context(task_id=task.id, attempt=result.attempt):
            async with deadline:
                output = await model.generate(judge_messages(plan, task, result), JudgeOutput)
    except TimeoutError as error:
        if deadline.expired():
            kind, message = FailureKind.TIMEOUT, f"no verdict within {timeout_seconds:g}s"
        else:
            kind, message = FailureKind.EXCEPTION, str(error)
        failure_error: Exception = error
    except (InvalidModelOutputError, ValidationError) as error:
        kind, message, failure_error = FailureKind.INVALID_OUTPUT, str(error), error
    except Exception as error:
        kind, message, failure_error = FailureKind.EXCEPTION, str(error), error
    else:
        return JudgeVerdict(
            task_id=task.id,
            attempt=result.attempt,
            decision=output.decision,
            reasons=output.reasons,
        )
    return ReviewFailure(
        task_id=task.id,
        attempt=result.attempt,
        kind=kind,
        error_type=type(failure_error).__name__,
        message=message,
    )


class JudgeNode:
    """LangGraph node: reviews every result the last worker step produced, concurrently."""

    def __init__(self, model: StructuredModel, *, timeout_seconds: float) -> None:
        if timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}")
        self.model = model
        self.timeout_seconds = timeout_seconds

    async def __call__(self, state: OrchestratorState) -> JudgeUpdate:
        with log_context(node=NODE_NAME):
            return await self._review(state)

    async def _review(self, state: OrchestratorState) -> JudgeUpdate:
        plan = state.get("plan")
        pending = results_to_review(state)
        if plan is None or not pending:
            return JudgeUpdate(verdicts={}, review_failures=[], trace=[])

        outcomes = await asyncio.gather(
            *(
                review_result(plan, result, model=self.model, timeout_seconds=self.timeout_seconds)
                for result in pending
            )
        )
        verdicts: dict[str, JudgeVerdict] = {}
        failures: list[ReviewFailure] = []
        trace: list[TraceEvent] = []
        for outcome in outcomes:
            if isinstance(outcome, ReviewFailure):
                failures.append(outcome)
                with log_context(task_id=outcome.task_id, attempt=outcome.attempt):
                    logger.warning(
                        "review of task %s attempt %d failed (%s, %s): %s",
                        outcome.task_id,
                        outcome.attempt,
                        outcome.kind,
                        outcome.error_type,
                        outcome.message,
                    )
                trace.append(
                    TraceEvent(
                        node=NODE_NAME,
                        event="review_failed",
                        task_id=outcome.task_id,
                        detail={
                            "attempt": outcome.attempt,
                            "kind": outcome.kind.value,
                            "error_type": outcome.error_type,
                            "message": outcome.message,
                        },
                    )
                )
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
