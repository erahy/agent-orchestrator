"""Planner agent: turns the run's objective into a validated :class:`Plan`.

A response is accepted only if it validates against the Plan schema and its dependency graph
passes :func:`validate_plan`. Every rejected attempt is recorded as a :class:`PlannerFailure`
and the model is re-asked with the rejection reasons, up to ``max_attempts`` calls in total. Each
call has ``timeout_seconds``; one that runs longer is cancelled and counts as a failed attempt.
If no attempt succeeds, the update carries ``plan=None`` and the full failure history; the
planner never raises for bad model output or provider errors.

With a :class:`~orchestrator.tools.ToolRegistry`, the prompt lists the registered tools and a plan
that names any other tool is rejected (``unknown_tool``) and re-asked (ADR 0010).
"""

import asyncio
import logging
from collections.abc import Iterable
from typing import TypedDict

from orchestrator.observability import log_context
from orchestrator.planning.dependencies import (
    IssueCode,
    PlanIssue,
    PlanValidationError,
    validate_plan,
)
from orchestrator.providers.base import InvalidModelOutputError, Message, Role, StructuredModel
from orchestrator.schema import (
    Plan,
    PlannerFailure,
    PlannerFailureKind,
    Task,
    TaskStatus,
    TraceEvent,
)
from orchestrator.state import OrchestratorState
from orchestrator.tools import ToolRegistry

NODE_NAME = "planner"

PLANNER_SYSTEM_PROMPT = """\
You are the planner in a multi-agent system. Break the user's objective into a small set of \
concrete tasks that independent worker agents can carry out.

Rules:
- Give every task a short unique id (letters, digits, '.', '_' or '-'), a title and \
self-contained instructions.
- In depends_on, list the ids of tasks whose results this task needs. Dependencies must name \
tasks in this plan and must not form a cycle.
- Tasks with no dependency path between them run in parallel, so only add real dependencies.
- In required_tools, list only the tools the task needs; in context_keys, only the shared \
context or upstream results it needs.
- Set objective to the user's objective.
"""

logger = logging.getLogger(__name__)


class PlannerUpdate(TypedDict):
    plan: Plan | None
    task_status: dict[str, TaskStatus]
    planner_failures: list[PlannerFailure]
    trace: list[TraceEvent]


def find_tool_issues(tasks: Iterable[Task], tools: ToolRegistry) -> list[PlanIssue]:
    """One issue per tool name on ``tasks`` that is not registered."""
    available = ", ".join(tools.names) or "none"
    return [
        PlanIssue(
            IssueCode.UNKNOWN_TOOL,
            f"task '{task.id}' requires unknown tool '{name}' (available: {available})",
            (task.id,),
        )
        for task in tasks
        for name in task.required_tools
        if name not in tools
    ]


def check_tools(plan: Plan, tools: ToolRegistry) -> None:
    """Raise :class:`PlanValidationError` if a task names a tool that is not registered."""
    issues = find_tool_issues(plan.tasks, tools)
    if issues:
        raise PlanValidationError(issues)


def tools_section(tools: ToolRegistry | None) -> str:
    """The part of a request to the planner's model that lists ``tools``; empty without them."""
    if tools is None:
        return ""
    listing = tools.describe() if len(tools) else "none"
    return "\n\nTools workers can call (list them in required_tools only where needed):\n" + listing


def planner_request(objective: str, tools: ToolRegistry | None = None) -> str:
    return f"Objective:\n{objective}{tools_section(tools)}"


async def plan_objective(
    objective: str,
    *,
    model: StructuredModel,
    max_attempts: int,
    timeout_seconds: float,
    tools: ToolRegistry | None = None,
) -> PlannerUpdate:
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be at least 1, got {max_attempts}")
    if timeout_seconds <= 0:
        raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}")

    messages = [
        Message(role=Role.SYSTEM, content=PLANNER_SYSTEM_PROMPT),
        Message(role=Role.USER, content=planner_request(objective, tools)),
    ]
    failures: list[PlannerFailure] = []
    trace = [
        TraceEvent(
            node=NODE_NAME,
            event="planning_started",
            detail={"model": model.name, "max_attempts": max_attempts},
        )
    ]

    for attempt in range(1, max_attempts + 1):
        rejected_output: str | None = None
        deadline = asyncio.timeout(timeout_seconds)
        try:
            async with deadline:
                plan = await model.generate(messages, Plan)
        except TimeoutError as error:
            # A TimeoutError raised by the provider itself is an exception, not our deadline.
            expired = deadline.expired()
            failure = PlannerFailure(
                attempt=attempt,
                kind=PlannerFailureKind.TIMEOUT if expired else PlannerFailureKind.EXCEPTION,
                error_type=type(error).__name__,
                message=f"no plan within {timeout_seconds:g}s" if expired else str(error),
            )
        except InvalidModelOutputError as error:
            failure = PlannerFailure(
                attempt=attempt,
                kind=PlannerFailureKind.INVALID_OUTPUT,
                error_type=type(error).__name__,
                message=str(error),
                details=error.errors,
            )
            rejected_output = error.raw_output
        except Exception as error:
            failure = PlannerFailure(
                attempt=attempt,
                kind=PlannerFailureKind.EXCEPTION,
                error_type=type(error).__name__,
                message=str(error),
            )
        else:
            try:
                validate_plan(plan)
                if tools is not None:
                    check_tools(plan, tools)
            except PlanValidationError as error:
                failure = PlannerFailure(
                    attempt=attempt,
                    kind=PlannerFailureKind.INVALID_PLAN,
                    error_type=type(error).__name__,
                    message=str(error),
                    details=tuple(issue.message for issue in error.issues),
                )
                rejected_output = plan.model_dump_json()
            else:
                task_ids = [task.id for task in plan.tasks]
                logger.info("plan accepted on attempt %d with tasks %s", attempt, task_ids)
                trace.append(
                    TraceEvent(
                        node=NODE_NAME,
                        event="plan_accepted",
                        detail={"attempt": attempt, "task_ids": list(task_ids)},
                    )
                )
                return PlannerUpdate(
                    plan=plan,
                    task_status=dict.fromkeys(task_ids, TaskStatus.PENDING),
                    planner_failures=failures,
                    trace=trace,
                )

        failures.append(failure)
        logger.warning(
            "plan rejected on attempt %d/%d (%s, %s): %s",
            attempt,
            max_attempts,
            failure.kind,
            failure.error_type,
            failure.message,
        )
        trace.append(
            TraceEvent(
                node=NODE_NAME,
                event="plan_rejected",
                detail={
                    "attempt": attempt,
                    "kind": failure.kind.value,
                    "error_type": failure.error_type,
                    "message": failure.message,
                },
            )
        )
        if rejected_output is not None:
            messages = [*messages, *_rejection_feedback(rejected_output, failure)]

    logger.error("planning failed after %d attempt(s)", max_attempts)
    trace.append(
        TraceEvent(node=NODE_NAME, event="planning_failed", detail={"attempts": max_attempts})
    )
    return PlannerUpdate(plan=None, task_status={}, planner_failures=failures, trace=trace)


class PlannerNode:
    """LangGraph node wrapping :func:`plan_objective` with an injected model."""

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

    async def __call__(self, state: OrchestratorState) -> PlannerUpdate:
        with log_context(node=NODE_NAME):
            return await plan_objective(
                state["objective"],
                model=self.model,
                max_attempts=self.max_attempts,
                timeout_seconds=self.timeout_seconds,
                tools=self.tools,
            )


def _rejection_feedback(rejected_output: str, failure: PlannerFailure) -> list[Message]:
    problems = "\n".join(f"- {detail}" for detail in failure.details) or f"- {failure.message}"
    return [
        Message(role=Role.ASSISTANT, content=rejected_output),
        Message(
            role=Role.USER,
            content=f"That plan was rejected:\n{problems}\nReturn a corrected plan.",
        ),
    ]
