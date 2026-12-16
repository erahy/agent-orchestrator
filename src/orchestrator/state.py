"""LangGraph state for an orchestration run, and the reducers that merge concurrent updates.

Workers fanned out in one superstep each return a partial update. LangGraph folds every update
for a key through that key's reducer, so each shared key below has a reducer that is safe when
several nodes write it in the same step. See docs/adr/0001-architecture-and-state-design.md.
"""

import operator
from typing import Annotated, Protocol, Required, TypedDict

from orchestrator.schema import (
    FinalReport,
    JudgeVerdict,
    Plan,
    PlannerFailure,
    Reassignment,
    ReviewFailure,
    TaskFailure,
    TaskStatus,
    TraceEvent,
    WorkerResult,
)


class ConflictingResultError(ValueError):
    """Two different results were written for the same task attempt."""


def merge_statuses(
    left: dict[str, TaskStatus], right: dict[str, TaskStatus]
) -> dict[str, TaskStatus]:
    return {**left, **right}


class _PerAttempt(Protocol):
    @property
    def task_id(self) -> str: ...

    @property
    def attempt(self) -> int: ...


def _merge_latest_attempt[R: _PerAttempt](
    left: dict[str, R], right: dict[str, R], what: str
) -> dict[str, R]:
    merged = dict(left)
    for task_id, incoming in right.items():
        if incoming.task_id != task_id:
            raise ValueError(
                f"{what} for task '{incoming.task_id}' was written under key '{task_id}'"
            )
        current = merged.get(task_id)
        if current is None or incoming.attempt > current.attempt:
            merged[task_id] = incoming
        elif incoming.attempt == current.attempt and incoming != current:
            raise ConflictingResultError(
                f"two different {what}s for task '{task_id}' attempt {incoming.attempt}"
            )
    return merged


def merge_results(
    left: dict[str, WorkerResult], right: dict[str, WorkerResult]
) -> dict[str, WorkerResult]:
    """Merge results keyed by task id; the highest attempt wins regardless of arrival order.

    Raises:
        ValueError: a key does not match its result's ``task_id``.
        ConflictingResultError: two different results claim the same task and attempt,
            which means the same attempt was dispatched twice.
    """
    return _merge_latest_attempt(left, right, "result")


def merge_verdicts(
    left: dict[str, JudgeVerdict], right: dict[str, JudgeVerdict]
) -> dict[str, JudgeVerdict]:
    """Merge judge verdicts keyed by task id with the same rules as :func:`merge_results`:
    the verdict on the latest attempt wins, two different verdicts on one attempt raise."""
    return _merge_latest_attempt(left, right, "verdict")


class OrchestratorState(TypedDict, total=False):
    objective: Required[str]
    run_id: str
    """Set by ``run_objective``; also on every log line of the run."""
    plan: Plan | None
    task_status: Annotated[dict[str, TaskStatus], merge_statuses]
    results: Annotated[dict[str, WorkerResult], merge_results]
    task_failures: Annotated[list[TaskFailure], operator.add]
    planner_failures: Annotated[list[PlannerFailure], operator.add]
    verdicts: Annotated[dict[str, JudgeVerdict], merge_verdicts]
    """The judge's verdict on the latest reviewed attempt of each task."""
    review_failures: Annotated[list[ReviewFailure], operator.add]
    reassignments: Annotated[list[Reassignment], operator.add]
    """Every planner reassignment of an abandoned task, accepted or failed, in run order."""
    trace: Annotated[list[TraceEvent], operator.add]
    final_report: FinalReport | None
    """Written once by the synthesizer at the end of the run."""
