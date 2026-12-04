"""Scheduler: decides which tasks run next and when the run is over.

The scheduler node runs once after the planner and once after every worker superstep. Because it
is a separate node reached by a plain edge, LangGraph runs it a single time after all workers of
a step have finished, so it sees their merged results. (A conditional edge on the worker node
itself would run once per worker, each seeing only its own writes: it could miss tasks that just
became ready, or dispatch the same task twice.)

One pass:

1. **Failed tasks are abandoned.** Retries and the judge do not exist yet, so a failed attempt
   is final. This is where the recovery policy will decide between ``retrying`` and
   ``abandoned``.
2. **Ready tasks are marked ``running``** and recorded in the trace. The graph's router then
   sends one :class:`WorkerInput` per running task (see :func:`dispatch_payloads`). Every worker
   writes ``succeeded`` or ``failed``, so after a worker step no task is left ``running`` and the
   running set is exactly what this pass dispatched.
3. **If nothing is ready, the run is over.** Tasks that depend on an abandoned task are reported
   as blocked in a ``run_finished`` trace event.

A task is dispatched only from ``pending`` (or ``retrying``, which nothing sets yet), so each
task runs at most once in this version and the loop always terminates.
"""

import logging
from typing import TypedDict

from pydantic import JsonValue

from orchestrator.planning.dependencies import ancestors, blocked_tasks, ready_tasks
from orchestrator.schema import Plan, TaskStatus, TraceEvent
from orchestrator.state import OrchestratorState
from orchestrator.workers.worker import WorkerInput

NODE_NAME = "scheduler"

ABANDON_REASON = "no retry policy yet; a failed attempt is final"

logger = logging.getLogger(__name__)


class SchedulerUpdate(TypedDict):
    task_status: dict[str, TaskStatus]
    trace: list[TraceEvent]


def schedule(state: OrchestratorState) -> SchedulerUpdate:
    plan = state.get("plan")
    if plan is None:
        return SchedulerUpdate(task_status={}, trace=[])

    statuses = dict(state.get("task_status", {}))
    updates: dict[str, TaskStatus] = {}
    trace: list[TraceEvent] = []

    for task in plan.tasks:
        if statuses.get(task.id) is TaskStatus.FAILED:
            updates[task.id] = TaskStatus.ABANDONED
            trace.append(
                TraceEvent(
                    node=NODE_NAME,
                    event="task_abandoned",
                    task_id=task.id,
                    detail={"reason": ABANDON_REASON},
                )
            )
    statuses.update(updates)

    ready = ready_tasks(plan, statuses)
    for task_id in ready:
        updates[task_id] = TaskStatus.RUNNING
        upstream, unresolved = upstream_context(plan, task_id)
        trace.append(
            TraceEvent(
                node=NODE_NAME,
                event="task_dispatched",
                task_id=task_id,
                detail={
                    "attempt": next_attempt(state, task_id),
                    "upstream": list[JsonValue](upstream),
                    "unresolved_context_keys": list[JsonValue](unresolved),
                },
            )
        )
    statuses.update(updates)

    if ready:
        logger.info("dispatching %s", ready)
    else:
        blocked = blocked_tasks(plan, statuses)
        succeeded = _with_status(plan, statuses, TaskStatus.SUCCEEDED)
        abandoned = _with_status(plan, statuses, TaskStatus.ABANDONED)
        logger.info(
            "run finished: succeeded %s, abandoned %s, blocked %s", succeeded, abandoned, blocked
        )
        trace.append(
            TraceEvent(
                node=NODE_NAME,
                event="run_finished",
                detail={
                    "succeeded": list[JsonValue](succeeded),
                    "abandoned": list[JsonValue](abandoned),
                    "blocked": {
                        task_id: list[JsonValue](blockers) for task_id, blockers in blocked.items()
                    },
                },
            )
        )
    return SchedulerUpdate(task_status=updates, trace=trace)


def upstream_context(plan: Plan, task_id: str) -> tuple[list[str], list[str]]:
    """Which upstream results a task's worker receives, and which context keys cannot be met.

    A worker gets the results of its direct dependencies, plus any transitive dependency named
    in ``context_keys``. All of these have succeeded by the time the task is ready, so the
    payload never depends on scheduling order. Context keys that name anything else (a task
    that is not upstream, or shared context, which does not exist yet) are returned as
    unresolved and left out.
    """
    task = next(task for task in plan.tasks if task.id == task_id)
    upstream_ids = ancestors(plan, task_id)
    wanted = set(task.depends_on) | (set(task.context_keys) & set(upstream_ids))
    upstream = [dep for dep in upstream_ids if dep in wanted]
    unresolved = [key for key in task.context_keys if key not in upstream_ids]
    return upstream, unresolved


def next_attempt(state: OrchestratorState, task_id: str) -> int:
    """One more than the highest attempt recorded for the task as a result or a failure."""
    attempts = [
        failure.attempt for failure in state.get("task_failures", ()) if failure.task_id == task_id
    ]
    result = state.get("results", {}).get(task_id)
    if result is not None:
        attempts.append(result.attempt)
    return max(attempts, default=0) + 1


def dispatch_payloads(state: OrchestratorState) -> list[WorkerInput]:
    """One worker payload per ``running`` task, in plan order; empty when the run is over."""
    plan = state.get("plan")
    if plan is None:
        return []
    statuses = state.get("task_status", {})
    results = state.get("results", {})
    payloads: list[WorkerInput] = []
    for task in plan.tasks:
        if statuses.get(task.id) is not TaskStatus.RUNNING:
            continue
        upstream, _ = upstream_context(plan, task.id)
        payloads.append(
            WorkerInput(
                task=task,
                attempt=next_attempt(state, task.id),
                upstream={dep: results[dep] for dep in upstream},
            )
        )
    return payloads


def _with_status(plan: Plan, statuses: dict[str, TaskStatus], status: TaskStatus) -> list[str]:
    return [task.id for task in plan.tasks if statuses.get(task.id) is status]
