"""Planner reassignment: one replacement task for a task the scheduler abandoned.

The scheduler decides whether an abandoned task may be reassigned (its line of replacements has
budget left, see ``ORCH_MAX_REASSIGNMENTS``) and, if so, dispatches nothing in that pass so the
graph routes here. The ``reassign`` node then asks the planner's model, once per waiting task and
in plan order, for a single replacement :class:`Task`, giving it the objective, the plan, the
abandoned task and its failure history.

A reply is accepted only if it validates as a ``Task``, uses an id that is new to the plan, does
not depend on an abandoned task, names only registered tools when the graph has a registry, and the
plan with the replacement inserted passes :func:`find_plan_issues` (no unknown dependency, no
cycle). The replacement goes into the plan
right after the abandoned task, tasks that depended on the abandoned task are re-pointed to it,
and the abandoned task stays in the plan with status ``abandoned``. After an unusable reply, a
provider error or a call that outlives its deadline the model is asked again, up to ``max_attempts``
calls per abandoned task. When none gives a usable replacement, the reassignment has failed and the
run continues as if reassignment were off. The node never raises for model errors. See
docs/adr/0006-planner-reassignment.md.
"""

import asyncio
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypedDict

from pydantic import JsonValue, ValidationError

from orchestrator.observability import log_context
from orchestrator.planning.dependencies import find_plan_issues
from orchestrator.planning.planner import find_tool_issues, tools_section
from orchestrator.providers.base import InvalidModelOutputError, Message, Role, StructuredModel
from orchestrator.schema import (
    JudgeVerdict,
    Plan,
    Reassignment,
    Task,
    TaskFailure,
    TaskStatus,
    TraceEvent,
    Verdict,
)
from orchestrator.state import OrchestratorState
from orchestrator.tools import ToolRegistry

NODE_NAME = "reassign"

REASSIGNMENT_SYSTEM_PROMPT = """\
You are the planner in a multi-agent system. One task of your plan was abandoned because every \
attempt at it failed or was rejected. Write ONE replacement task that achieves the same part of \
the objective in a different way.

Rules:
- Give the replacement a new id (letters, digits, '.', '_' or '-') that is not used in the plan.
- Read the failure history and avoid the approach that failed.
- In depends_on, name only tasks of the plan that are not abandoned, and never a task that \
depends on the abandoned task: those tasks will use the replacement's result instead.
- Write self-contained instructions; list only the tools and context keys the task needs.
"""

logger = logging.getLogger(__name__)


class ReassignUpdate(TypedDict):
    plan: Plan | None
    task_status: dict[str, TaskStatus]
    reassignments: list[Reassignment]
    trace: list[TraceEvent]


@dataclass(frozen=True)
class _Replacement:
    plan: Plan
    task: Task


@dataclass(frozen=True)
class _Unusable:
    """Why one call gave no replacement, and what to tell the model before asking again."""

    failure: str
    feedback: tuple[Message, ...] = ()


def awaiting_reassignment(
    plan: Plan, statuses: Mapping[str, TaskStatus], reassignments: Sequence[Reassignment]
) -> list[str]:
    """Abandoned tasks that have no reassignment record yet, in plan order."""
    handled = {record.abandoned_id for record in reassignments}
    return [
        task.id
        for task in plan.tasks
        if statuses.get(task.id) is TaskStatus.ABANDONED and task.id not in handled
    ]


def lineage_origin(reassignments: Sequence[Reassignment], task_id: str) -> str:
    """The originally planned task that ``task_id`` replaces, directly or through other
    replacements; ``task_id`` itself when it was part of the first plan."""
    for record in reassignments:
        if record.replacement_id == task_id:
            return record.origin_id
    return task_id


def replacements_made(reassignments: Sequence[Reassignment], origin_id: str) -> int:
    """How many replacements the planner has added for the line starting at ``origin_id``."""
    return sum(1 for r in reassignments if r.origin_id == origin_id and r.accepted)


def reassigned_to(reassignments: Sequence[Reassignment]) -> dict[str, str]:
    """Abandoned task id -> id of the replacement accepted for it."""
    return {r.abandoned_id: r.replacement_id for r in reassignments if r.replacement_id is not None}


def abandon_reason(state: OrchestratorState, task_id: str) -> str:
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


def failure_history(state: OrchestratorState, task_id: str) -> list[str]:
    """One line per unsuccessful attempt of the task, oldest first.

    Failures come from ``task_failures``. ``verdicts`` keeps only the latest verdict per task, so
    earlier rejections are read from the judge's ``result_rejected`` trace events.
    """
    entries: list[tuple[int, str]] = [
        (
            failure.attempt,
            f"attempt {failure.attempt} failed ({failure.kind.value}, {failure.error_type}): "
            f"{failure.message}",
        )
        for failure in state.get("task_failures", ())
        if failure.task_id == task_id
    ]
    for event in state.get("trace", ()):
        if event.task_id != task_id or event.event != "result_rejected":
            continue
        attempt, decision = event.detail.get("attempt"), event.detail.get("decision")
        reasons = event.detail.get("reasons")
        if not isinstance(attempt, int):
            continue
        reason_text = "; ".join(str(r) for r in reasons) if isinstance(reasons, list) else ""
        entries.append(
            (attempt, f"attempt {attempt} rejected by the judge ({decision}): {reason_text}")
        )
    return [text for _, text in sorted(entries, key=lambda entry: entry[0])]


def reassignment_messages(
    plan: Plan,
    statuses: Mapping[str, TaskStatus],
    task: Task,
    history: Sequence[str],
    tools: ToolRegistry | None = None,
) -> list[Message]:
    tasks = [
        {
            **item.model_dump(mode="json"),
            "status": statuses.get(item.id, TaskStatus.PENDING).value,
        }
        for item in plan.tasks
    ]
    dependants = [other.id for other in plan.tasks if task.id in other.depends_on]
    content = (
        f"Objective:\n{plan.objective}\n\n"
        f"Current plan:\n{json.dumps(tasks, indent=2)}\n\n"
        f"Abandoned task:\n{task.model_dump_json(indent=2)}\n\n"
        f"Failure history:\n{chr(10).join(f'- {line}' for line in history) or '- none recorded'}"
        f"\n\nTasks that will depend on the replacement: {', '.join(dependants) or 'none'}"
        f"{tools_section(tools)}"
    )
    return [
        Message(role=Role.SYSTEM, content=REASSIGNMENT_SYSTEM_PROMPT),
        Message(role=Role.USER, content=content),
    ]


def replace_task(
    plan: Plan,
    statuses: Mapping[str, TaskStatus],
    abandoned_id: str,
    replacement: Task,
    tools: ToolRegistry | None = None,
) -> tuple[Plan | None, list[str]]:
    """The plan with ``replacement`` inserted after ``abandoned_id`` and its dependants
    re-pointed, or ``None`` and the reasons the replacement cannot be used.

    Without ``tools`` its tool names are not checked."""
    problems: list[str] = []
    if any(task.id == replacement.id for task in plan.tasks):
        problems.append(f"task id '{replacement.id}' is already used in the plan")
    problems.extend(
        f"depends on abandoned task '{dep}'"
        for dep in replacement.depends_on
        if statuses.get(dep) is TaskStatus.ABANDONED
    )
    if tools is not None:
        problems.extend(issue.message for issue in find_tool_issues([replacement], tools))
    if problems:
        return None, problems

    tasks: list[Task] = []
    for task in plan.tasks:
        tasks.append(_repoint(task, abandoned_id, replacement.id))
        if task.id == abandoned_id:
            tasks.append(replacement)
    issues = find_plan_issues(tasks)
    if issues:
        return None, [issue.message for issue in issues]
    return Plan(objective=plan.objective, tasks=tuple(tasks)), []


async def reassign_abandoned(
    state: OrchestratorState,
    *,
    model: StructuredModel,
    max_attempts: int,
    timeout_seconds: float,
    tools: ToolRegistry | None = None,
) -> ReassignUpdate:
    """Ask the planner for one replacement per task awaiting reassignment, in plan order.

    Each task gets up to ``max_attempts`` calls and ``timeout_seconds`` bounds each call, not the
    whole pass.
    """
    plan = state.get("plan")
    if plan is None:
        return ReassignUpdate(plan=None, task_status={}, reassignments=[], trace=[])
    statuses = dict(state.get("task_status", {}))
    records = list(state.get("reassignments", ()))
    status_updates: dict[str, TaskStatus] = {}
    new_records: list[Reassignment] = []
    trace: list[TraceEvent] = []

    for task_id in awaiting_reassignment(plan, statuses, records):
        task = next(item for item in plan.tasks if item.id == task_id)
        origin = lineage_origin(records, task_id)
        reason = abandon_reason(state, task_id)
        history = failure_history(state, task_id)
        messages = reassignment_messages(plan, statuses, task, history, tools)
        with log_context(task_id=task_id):
            outcome, failures = await _ask_until_usable(
                model, messages, plan, statuses, task_id, max_attempts, timeout_seconds, tools
            )
        asked_again = failures[:-1] if outcome is None else failures
        trace.extend(
            TraceEvent(
                node=NODE_NAME,
                event="reassignment_attempt_failed",
                task_id=task_id,
                detail={"abandoned": task_id, "planner_attempt": number, "failure": failure},
            )
            for number, failure in enumerate(asked_again, start=1)
        )
        if outcome is None:
            record = Reassignment(
                abandoned_id=task_id, origin_id=origin, reason=reason, failure=failures[-1]
            )
            with log_context(task_id=task_id):
                logger.warning(
                    "reassignment of %s failed after %d attempt(s)", task_id, len(failures)
                )
            trace.append(failed_event(NODE_NAME, record, planner_attempt=len(failures)))
        else:
            plan, replacement = outcome.plan, outcome.task
            dependants = [t.id for t in plan.tasks if replacement.id in t.depends_on]
            statuses[replacement.id] = status_updates[replacement.id] = TaskStatus.PENDING
            record = Reassignment(
                abandoned_id=task_id,
                origin_id=origin,
                reason=reason,
                replacement_id=replacement.id,
            )
            with log_context(task_id=task_id):
                logger.info("task %s reassigned to %s", task_id, replacement.id)
            trace.append(
                TraceEvent(
                    node=NODE_NAME,
                    event="task_reassigned",
                    task_id=task_id,
                    detail={
                        "abandoned": task_id,
                        "replacement": replacement.id,
                        "reason": reason,
                        "origin": origin,
                        "title": replacement.title,
                        "depends_on": list[JsonValue](replacement.depends_on),
                        "repointed": list[JsonValue](dependants),
                    },
                )
            )
        records.append(record)
        new_records.append(record)

    return ReassignUpdate(
        plan=plan, task_status=status_updates, reassignments=new_records, trace=trace
    )


def failed_event(
    node: str, record: Reassignment, *, planner_attempt: int | None = None
) -> TraceEvent:
    """The ``reassignment_failed`` trace event for a failed record.

    ``planner_attempt`` is the number of the last planner call; ``None`` when the planner was not
    asked because the budget was spent.
    """
    detail: dict[str, JsonValue] = {
        "abandoned": record.abandoned_id,
        "reason": record.reason,
        "origin": record.origin_id,
        "failure": record.failure,
    }
    if planner_attempt is not None:
        detail["planner_attempt"] = planner_attempt
    return TraceEvent(
        node=node, event="reassignment_failed", task_id=record.abandoned_id, detail=detail
    )


class ReassignNode:
    """LangGraph node wrapping :func:`reassign_abandoned` with the planner's model."""

    def __init__(
        self,
        model: StructuredModel,
        *,
        max_attempts: int,
        timeout_seconds: float,
        tools: ToolRegistry | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be at least 1, got {max_attempts}")
        if timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}")
        self.model = model
        self.max_attempts = max_attempts
        self.timeout_seconds = timeout_seconds
        self.tools = tools

    async def __call__(self, state: OrchestratorState) -> ReassignUpdate:
        with log_context(node=NODE_NAME):
            return await reassign_abandoned(
                state,
                model=self.model,
                max_attempts=self.max_attempts,
                timeout_seconds=self.timeout_seconds,
                tools=self.tools,
            )


async def _ask_until_usable(
    model: StructuredModel,
    messages: list[Message],
    plan: Plan,
    statuses: Mapping[str, TaskStatus],
    abandoned_id: str,
    max_attempts: int,
    timeout_seconds: float,
    tools: ToolRegistry | None,
) -> tuple[_Replacement | None, list[str]]:
    """The first usable replacement, or ``None``, and why each earlier call gave none.

    An unusable reply is sent back with the reasons. After an exception or a timeout there is
    nothing to correct and the same request is repeated.
    """
    failures: list[str] = []
    for attempt in range(1, max_attempts + 1):
        outcome = await _ask_for_replacement(
            model, messages, plan, statuses, abandoned_id, timeout_seconds, tools
        )
        if isinstance(outcome, _Replacement):
            return outcome, failures
        logger.warning(
            "replacement for %s unusable on try %d/%d: %s",
            abandoned_id,
            attempt,
            max_attempts,
            outcome.failure,
        )
        failures.append(outcome.failure)
        messages = [*messages, *outcome.feedback]
    return None, failures


async def _ask_for_replacement(
    model: StructuredModel,
    messages: list[Message],
    plan: Plan,
    statuses: Mapping[str, TaskStatus],
    abandoned_id: str,
    timeout_seconds: float,
    tools: ToolRegistry | None,
) -> _Replacement | _Unusable:
    deadline = asyncio.timeout(timeout_seconds)
    try:
        async with deadline:
            replacement = await model.generate(messages, Task)
    except TimeoutError as error:
        if deadline.expired():
            return _Unusable(f"timeout: no replacement within {timeout_seconds:g}s")
        return _Unusable(f"exception: {type(error).__name__}: {error}")
    except InvalidModelOutputError as error:
        return _Unusable(
            f"invalid_output: {type(error).__name__}: {error}",
            _rejection_feedback(error.raw_output, error.errors or (str(error),)),
        )
    except ValidationError as error:
        return _Unusable(f"invalid_output: {type(error).__name__}: {error}")
    except Exception as error:
        return _Unusable(f"exception: {type(error).__name__}: {error}")
    new_plan, problems = replace_task(plan, statuses, abandoned_id, replacement, tools)
    if new_plan is None:
        return _Unusable(
            f"invalid_replacement: {'; '.join(problems)}",
            _rejection_feedback(replacement.model_dump_json(), problems),
        )
    return _Replacement(new_plan, replacement)


def _rejection_feedback(rejected_output: str, problems: Sequence[str]) -> tuple[Message, ...]:
    listing = "\n".join(f"- {problem}" for problem in problems)
    return (
        Message(role=Role.ASSISTANT, content=rejected_output),
        Message(
            role=Role.USER,
            content=f"That replacement was rejected:\n{listing}\nReturn a corrected task.",
        ),
    )


def _repoint(task: Task, old: str, new: str) -> Task:
    if old not in task.depends_on and old not in task.context_keys:
        return task
    return task.model_copy(
        update={
            "depends_on": tuple(new if dep == old else dep for dep in task.depends_on),
            "context_keys": tuple(new if key == old else key for key in task.context_keys),
        }
    )
