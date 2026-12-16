"""Scheduler: decides which tasks run next and when the run is over.

The scheduler node runs once after the planner and once after every judge pass (which follows
every worker superstep). Because it is a separate node reached by a plain edge, LangGraph runs it
a single time after all workers of a step have finished, so it sees their merged results and the
judge's verdicts. (A conditional edge on the worker node itself would run once per worker, each
seeing only its own writes: it could miss tasks that just became ready, or dispatch the same task
twice.)

One pass:

1. **Retry policy.** A task needs another attempt when its last attempt ``failed`` or the judge
   rejected its result (``revise`` or ``retry``). It becomes ``retrying`` while it has used fewer
   than ``max_attempts`` attempts, otherwise ``abandoned``. A ``revise`` verdict's reasons are
   passed to the next attempt as feedback.
2. **Ready tasks are marked ``running``** and recorded in the trace. The graph's router then
   sends one :class:`WorkerInput` per running task (see :func:`dispatch_payloads`). Every worker
   writes ``succeeded`` or ``failed``, so after a worker step no task is left ``running`` and the
   running set is exactly what this pass dispatched.
3. **Reassignment.** When ``max_reassignments`` is above 0, every abandoned task without a
   reassignment record is checked against its lineage's budget (replacements already made for
   the originally planned task it descends from). If the budget is spent, the scheduler records
   a failed :class:`Reassignment` (``reassignment_failed``). Otherwise it dispatches nothing in
   this pass, so the graph routes to the ``reassign`` node (see :func:`awaits_reassignment`);
   the next pass dispatches the replacement and everything else that is ready.
4. **If nothing is ready, the run is over.** Tasks that depend on an abandoned task are reported
   as blocked, and accepted results whose review failed as unreviewed, in a ``run_finished``
   trace event.

Every attempt raises a task's attempt count and no task gets more than ``max_attempts``; every
abandoned task gets at most one reassignment record and each lineage at most
``max_reassignments`` replacements, so the number of tasks is bounded and the loop always
terminates.
"""

import logging
from typing import TypedDict

from pydantic import JsonValue

from orchestrator.observability import log_context
from orchestrator.planning.dependencies import ancestors, blocked_tasks, ready_tasks
from orchestrator.planning.reassignment import (
    abandon_reason,
    awaiting_reassignment,
    failed_event,
    lineage_origin,
    replacements_made,
)
from orchestrator.schema import (
    JudgeVerdict,
    Plan,
    Reassignment,
    TaskFailure,
    TaskStatus,
    TraceEvent,
    Verdict,
)
from orchestrator.state import OrchestratorState
from orchestrator.workers.worker import WorkerInput

NODE_NAME = "scheduler"

logger = logging.getLogger(__name__)


class SchedulerUpdate(TypedDict):
    task_status: dict[str, TaskStatus]
    reassignments: list[Reassignment]
    trace: list[TraceEvent]


def schedule(
    state: OrchestratorState, *, max_attempts: int, max_reassignments: int = 0
) -> SchedulerUpdate:
    """One scheduler pass; ``max_attempts`` is the first attempt plus the allowed retries and
    ``max_reassignments`` the replacements allowed per lineage (0: no reassignment)."""
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be at least 1, got {max_attempts}")
    if max_reassignments < 0:
        raise ValueError(f"max_reassignments must not be negative, got {max_reassignments}")
    plan = state.get("plan")
    if plan is None:
        return SchedulerUpdate(task_status={}, reassignments=[], trace=[])

    statuses = dict(state.get("task_status", {}))
    updates: dict[str, TaskStatus] = {}
    trace: list[TraceEvent] = []

    for task in plan.tasks:
        cause = retry_cause(state, task.id)
        if cause is None:
            continue
        used = next_attempt(state, task.id) - 1
        detail: dict[str, JsonValue]
        if used < max_attempts:
            updates[task.id] = TaskStatus.RETRYING
            event, detail = "task_retry_scheduled", {"next_attempt": used + 1}
        else:
            updates[task.id] = TaskStatus.ABANDONED
            event = "task_abandoned"
            detail = {"reason": f"retry budget exhausted after {used} attempt(s)"}
        trace.append(
            TraceEvent(
                node=NODE_NAME,
                event=event,
                task_id=task.id,
                detail={**detail, **_describe_cause(cause)},
            )
        )
    statuses.update(updates)

    records: list[Reassignment] = []
    if max_reassignments > 0:
        known = state.get("reassignments", [])
        waiting: list[str] = []
        for task_id in awaiting_reassignment(plan, statuses, known):
            origin = lineage_origin(known, task_id)
            made = replacements_made(known, origin)
            if made < max_reassignments:
                waiting.append(task_id)
                continue
            record = Reassignment(
                abandoned_id=task_id,
                origin_id=origin,
                reason=abandon_reason(state, task_id),
                failure=(
                    f"reassignment budget spent: {made} of {max_reassignments} replacement(s) "
                    f"already made for '{origin}'"
                ),
            )
            records.append(record)
            trace.append(failed_event(NODE_NAME, record))
        if waiting:
            logger.info("waiting for the planner to reassign %s", waiting)
            return SchedulerUpdate(task_status=updates, reassignments=records, trace=trace)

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
        unreviewed = unreviewed_tasks(state, succeeded)
        logger.info(
            "run finished: succeeded %s (unreviewed %s), abandoned %s, blocked %s",
            succeeded,
            unreviewed,
            abandoned,
            blocked,
        )
        trace.append(
            TraceEvent(
                node=NODE_NAME,
                event="run_finished",
                detail={
                    "succeeded": list[JsonValue](succeeded),
                    "unreviewed": list[JsonValue](unreviewed),
                    "abandoned": list[JsonValue](abandoned),
                    "blocked": {
                        task_id: list[JsonValue](blockers) for task_id, blockers in blocked.items()
                    },
                },
            )
        )
    return SchedulerUpdate(task_status=updates, reassignments=records, trace=trace)


def awaits_reassignment(state: OrchestratorState) -> bool:
    """Whether an abandoned task still has no reassignment record.

    Read by the graph's router after a scheduler pass that dispatched nothing, and only when
    reassignment is enabled: the scheduler records the tasks it will not reassign, so any task
    left without a record is one it handed to the ``reassign`` node.
    """
    plan = state.get("plan")
    if plan is None:
        return False
    statuses = state.get("task_status", {})
    return bool(awaiting_reassignment(plan, statuses, state.get("reassignments", [])))


def retry_cause(state: OrchestratorState, task_id: str) -> TaskFailure | JudgeVerdict | None:
    """Why a task needs another attempt: its last attempt's failure, or the judge's rejection of
    its latest result. ``None`` when it does not need one."""
    status = state.get("task_status", {}).get(task_id)
    if status is TaskStatus.FAILED:
        failures = [f for f in state.get("task_failures", ()) if f.task_id == task_id]
        if not failures:
            raise ValueError(f"task '{task_id}' is failed but has no recorded failure")
        return max(failures, key=lambda failure: failure.attempt)
    if status is TaskStatus.SUCCEEDED:
        result = state.get("results", {}).get(task_id)
        verdict = state.get("verdicts", {}).get(task_id)
        if (
            result is not None
            and verdict is not None
            and verdict.attempt == result.attempt
            and verdict.decision is not Verdict.ACCEPT
        ):
            return verdict
    return None


def revision_feedback(state: OrchestratorState, task_id: str) -> tuple[str, ...]:
    """The judge's reasons when it asked to revise the task's latest result; else empty."""
    result = state.get("results", {}).get(task_id)
    verdict = state.get("verdicts", {}).get(task_id)
    if (
        result is None
        or verdict is None
        or verdict.attempt != result.attempt
        or verdict.decision is not Verdict.REVISE
        or next_attempt(state, task_id) != result.attempt + 1
    ):
        return ()
    return verdict.reasons


def unreviewed_tasks(state: OrchestratorState, task_ids: list[str]) -> list[str]:
    """Tasks among ``task_ids`` whose latest result the judge failed to review."""
    results = state.get("results", {})
    failed = {(f.task_id, f.attempt) for f in state.get("review_failures", ())}
    return [
        task_id
        for task_id in task_ids
        if task_id in results and (task_id, results[task_id].attempt) in failed
    ]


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
                feedback=revision_feedback(state, task.id),
            )
        )
    return payloads


class SchedulerNode:
    """LangGraph node wrapping :func:`schedule` with the run's retry and reassignment budgets."""

    def __init__(self, *, max_task_retries: int, max_reassignments: int = 0) -> None:
        if max_task_retries < 0:
            raise ValueError(f"max_task_retries must not be negative, got {max_task_retries}")
        if max_reassignments < 0:
            raise ValueError(f"max_reassignments must not be negative, got {max_reassignments}")
        self.max_attempts = max_task_retries + 1
        self.max_reassignments = max_reassignments

    def __call__(self, state: OrchestratorState) -> SchedulerUpdate:
        with log_context(node=NODE_NAME):
            return schedule(
                state, max_attempts=self.max_attempts, max_reassignments=self.max_reassignments
            )


def _describe_cause(cause: TaskFailure | JudgeVerdict) -> dict[str, JsonValue]:
    if isinstance(cause, TaskFailure):
        return {
            "cause": "failure",
            "failed_attempt": cause.attempt,
            "kind": cause.kind.value,
            "error_type": cause.error_type,
        }
    return {
        "cause": "verdict",
        "failed_attempt": cause.attempt,
        "decision": cause.decision.value,
        "reasons": list[JsonValue](cause.reasons),
    }


def _with_status(plan: Plan, statuses: dict[str, TaskStatus], status: TaskStatus) -> list[str]:
    return [task.id for task in plan.tasks if statuses.get(task.id) is status]
