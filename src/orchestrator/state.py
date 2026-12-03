"""LangGraph state for an orchestration run, and the reducers that merge concurrent updates.

Workers fanned out in one superstep each return a partial update. LangGraph folds every update
for a key through that key's reducer, so each shared key below has a reducer that is safe when
several nodes write it in the same step. See docs/adr/0001-architecture-and-state-design.md.
"""

import operator
from typing import Annotated, Required, TypedDict

from orchestrator.schema import (
    Plan,
    PlannerFailure,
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


def merge_results(
    left: dict[str, WorkerResult], right: dict[str, WorkerResult]
) -> dict[str, WorkerResult]:
    """Merge results keyed by task id; the highest attempt wins regardless of arrival order.

    Raises:
        ValueError: a key does not match its result's ``task_id``.
        ConflictingResultError: two different results claim the same task and attempt,
            which means the same attempt was dispatched twice.
    """
    merged = dict(left)
    for task_id, incoming in right.items():
        if incoming.task_id != task_id:
            raise ValueError(
                f"result for task '{incoming.task_id}' was written under key '{task_id}'"
            )
        current = merged.get(task_id)
        if current is None or incoming.attempt > current.attempt:
            merged[task_id] = incoming
        elif incoming.attempt == current.attempt and incoming != current:
            raise ConflictingResultError(
                f"two different results for task '{task_id}' attempt {incoming.attempt}"
            )
    return merged


class OrchestratorState(TypedDict, total=False):
    objective: Required[str]
    plan: Plan | None
    task_status: Annotated[dict[str, TaskStatus], merge_statuses]
    results: Annotated[dict[str, WorkerResult], merge_results]
    task_failures: Annotated[list[TaskFailure], operator.add]
    planner_failures: Annotated[list[PlannerFailure], operator.add]
    trace: Annotated[list[TraceEvent], operator.add]
