"""Worker agent: runs one attempt of one task and turns every outcome into a state update.

A worker receives only its own payload (:class:`WorkerInput`): the task, which carries the tools
it may use, its attempt number and the results of the upstream tasks it is allowed to read. It
never sees the rest of the graph state.

Each attempt runs under a hard wall-clock budget. A provider exception, a timeout and output
that does not validate as :class:`WorkerOutput` each become a :class:`TaskFailure` with status
``failed``; the worker never raises for them, so one bad task cannot crash the run.

With a :class:`~orchestrator.tools.ToolRegistry`, a task that lists a registered tool runs as a
bounded loop of turns (ADR 0010): the model answers a :class:`WorkerTurn` with either a tool call,
whose result is sent back, or the final output. Tool problems are reported to the model, never
raised; the attempt timeout covers the whole loop.
"""

import asyncio
import json
import logging
import time
from collections.abc import Sequence
from typing import TypedDict

from pydantic import JsonValue, ValidationError

from orchestrator.observability import log_context
from orchestrator.providers.base import InvalidModelOutputError, Message, Role, StructuredModel
from orchestrator.schema import (
    FailureKind,
    Task,
    TaskFailure,
    TaskStatus,
    ToolCall,
    TraceEvent,
    WorkerOutput,
    WorkerResult,
    WorkerTurn,
)
from orchestrator.tools import ToolArgumentsError, ToolError, ToolRegistry

NODE_NAME = "worker"

TASK_ID_PREFIX = "Task id: "
"""First line of every worker and judge request; :func:`task_script_key` reads the task id."""

WORKER_SYSTEM_PROMPT = """\
You are a worker in a multi-agent system. Carry out exactly one task.

Rules:
- Use only the information given: the task, its instructions and the upstream results listed.
- Use only the tools listed as allowed for this task.
- Put a short plain-language summary of what you produced in summary, and any structured \
output in data.
- If reviewer feedback on a previous attempt is given, address every point of it.
"""

TOOL_USE_INSTRUCTIONS = (
    'To use a tool, reply with tool_call set to {"tool": <name>, "arguments": {...}} and output '
    "left out; the result comes back in the next message. Call one tool per reply. When the task "
    "is done, reply with output set and tool_call left out."
)

DEFAULT_MAX_TOOL_CALLS = 5
TRACE_RESULT_LIMIT = 500
"""Characters of a tool result kept in a trace event; longer results are cut."""

logger = logging.getLogger(__name__)


class WorkerInput(TypedDict):
    """Everything one worker attempt receives; sent to the worker node through ``Send``."""

    task: Task
    attempt: int
    upstream: dict[str, WorkerResult]
    """Results of the upstream tasks this task may read, keyed by task id."""
    feedback: tuple[str, ...]
    """The judge's reasons when it asked for a revision of the previous attempt; else empty."""


class WorkerUpdate(TypedDict):
    task_status: dict[str, TaskStatus]
    results: dict[str, WorkerResult]
    task_failures: list[TaskFailure]
    trace: list[TraceEvent]


def worker_messages(payload: WorkerInput, tools: ToolRegistry | None = None) -> list[Message]:
    """The first request of an attempt. Without ``tools``, tool names are listed as text only."""
    task = payload["task"]
    tools_text = _tools_text(task, tools)
    upstream = {
        task_id: result.model_dump(mode="json", include={"summary", "data"})
        for task_id, result in payload["upstream"].items()
    }
    upstream_text = json.dumps(upstream, indent=2, sort_keys=True) if upstream else "none"
    content = (
        f"{TASK_ID_PREFIX}{task.id}\n"
        f"Title: {task.title}\n\n"
        f"Instructions:\n{task.instructions}\n\n"
        f"Allowed tools:{tools_text}\n\n"
        f"Upstream results:\n{upstream_text}"
    )
    if payload["feedback"]:
        points = "\n".join(f"- {reason}" for reason in payload["feedback"])
        content += f"\n\nReviewer feedback on the previous attempt:\n{points}"
    return [
        Message(role=Role.SYSTEM, content=WORKER_SYSTEM_PROMPT),
        Message(role=Role.USER, content=content),
    ]


def task_script_key(messages: Sequence[Message], schema_name: str) -> str:
    """Script key for a keyed :class:`~orchestrator.providers.ScriptedModel`: the task id.

    Usable as ``ScriptedModel.keyed(scripts_by_task_id, key=task_script_key)`` for workers and
    for the judge, whose requests start with the same ``Task id:`` line.

    Raises:
        ValueError: the request is not about a single task.
    """
    for message in messages:
        if message.role is Role.USER:
            first_line = message.content.partition("\n")[0]
            if first_line.startswith(TASK_ID_PREFIX):
                return first_line.removeprefix(TASK_ID_PREFIX)
            break
    raise ValueError(f"not a task request (schema {schema_name}): no '{TASK_ID_PREFIX}' line")


def _tools_text(task: Task, tools: ToolRegistry | None) -> str:
    """The text after ``Allowed tools:``, starting with its separator."""
    if tools is None:
        return " " + (", ".join(task.required_tools) if task.required_tools else "none")
    usable = tools.available(task.required_tools)
    missing = [name for name in task.required_tools if name not in usable]
    missing_text = f"not available here: {', '.join(missing)}" if missing else ""
    if not usable:
        return " none" + (f"; {missing_text}" if missing_text else "")
    lines = [
        tools.describe(usable),
        *([missing_text] if missing_text else []),
        TOOL_USE_INSTRUCTIONS,
    ]
    return "\n" + "\n".join(lines)


async def run_worker_attempt(
    payload: WorkerInput,
    *,
    model: StructuredModel,
    timeout_seconds: float,
    tools: ToolRegistry | None = None,
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
) -> WorkerUpdate:
    if timeout_seconds <= 0:
        raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}")
    if max_tool_calls < 1:
        raise ValueError(f"max_tool_calls must be at least 1, got {max_tool_calls}")

    task, attempt = payload["task"], payload["attempt"]
    usable = () if tools is None else tools.available(task.required_tools)
    started = TraceEvent(
        node=NODE_NAME,
        event="attempt_started",
        task_id=task.id,
        detail={
            "attempt": attempt,
            "model": model.name,
            "timeout_seconds": timeout_seconds,
            "tools": list(task.required_tools),
            "usable_tools": list(usable),
            "upstream": list(payload["upstream"]),
            "feedback": list(payload["feedback"]),
        },
    )
    clock = time.perf_counter()
    deadline = asyncio.timeout(timeout_seconds)
    kind: FailureKind
    tool_events: list[TraceEvent] = []
    try:
        async with deadline:
            if tools is not None and usable:
                output = await _tool_loop(
                    payload,
                    model=model,
                    tools=tools,
                    max_tool_calls=max_tool_calls,
                    events=tool_events,
                )
            else:
                output = await model.generate(worker_messages(payload, tools), WorkerOutput)
        result = WorkerResult(
            task_id=task.id, attempt=attempt, summary=output.summary, data=output.data
        )
    except TimeoutError as error:
        # asyncio.timeout re-raises its own expiry as TimeoutError; a TimeoutError raised by the
        # provider itself (e.g. an HTTP read timeout) is an ordinary exception.
        if deadline.expired():
            kind, message = FailureKind.TIMEOUT, f"no response within {timeout_seconds:g}s"
        else:
            kind, message = FailureKind.EXCEPTION, str(error)
        failure_error: Exception = error
    except (InvalidModelOutputError, ValidationError) as error:
        kind, message, failure_error = FailureKind.INVALID_OUTPUT, str(error), error
    except Exception as error:
        kind, message, failure_error = FailureKind.EXCEPTION, str(error), error
    else:
        elapsed_ms = _elapsed_ms(clock)
        logger.info("task %s attempt %d succeeded in %d ms", task.id, attempt, elapsed_ms)
        return WorkerUpdate(
            task_status={task.id: TaskStatus.SUCCEEDED},
            results={task.id: result},
            task_failures=[],
            trace=[
                started,
                *tool_events,
                TraceEvent(
                    node=NODE_NAME,
                    event="attempt_succeeded",
                    task_id=task.id,
                    detail={"attempt": attempt, "elapsed_ms": elapsed_ms},
                ),
            ],
        )

    elapsed_ms = _elapsed_ms(clock)
    failure = TaskFailure(
        task_id=task.id,
        attempt=attempt,
        kind=kind,
        error_type=type(failure_error).__name__,
        message=message,
    )
    logger.warning(
        "task %s attempt %d failed after %d ms (%s, %s): %s",
        task.id,
        attempt,
        elapsed_ms,
        failure.kind,
        failure.error_type,
        failure.message,
    )
    detail: dict[str, JsonValue] = {
        "attempt": attempt,
        "kind": failure.kind.value,
        "error_type": failure.error_type,
        "message": failure.message,
        "elapsed_ms": elapsed_ms,
    }
    return WorkerUpdate(
        task_status={task.id: TaskStatus.FAILED},
        results={},
        task_failures=[failure],
        trace=[
            started,
            *tool_events,
            TraceEvent(node=NODE_NAME, event="attempt_failed", task_id=task.id, detail=detail),
        ],
    )


async def _tool_loop(
    payload: WorkerInput,
    *,
    model: StructuredModel,
    tools: ToolRegistry,
    max_tool_calls: int,
    events: list[TraceEvent],
) -> WorkerOutput:
    """Ask for turns until the model returns its output; after ``max_tool_calls`` calls the next
    request asks for a plain :class:`WorkerOutput`. Trace events are appended to ``events`` as
    calls happen, so they survive a timeout or a failure later in the loop."""
    usable = tools.available(payload["task"].required_tools)
    messages = worker_messages(payload, tools)
    for number in range(1, max_tool_calls + 1):
        turn = await model.generate(messages, WorkerTurn)
        if turn.output is not None:
            return turn.output
        if turn.tool_call is None:  # pragma: no cover - WorkerTurn guarantees one is set
            raise AssertionError("WorkerTurn without tool_call or output")
        reply, event = await _call_tool(
            turn.tool_call,
            tools=tools,
            usable=usable,
            number=number,
            limit=max_tool_calls,
            attempt=payload["attempt"],
            task_id=payload["task"].id,
        )
        events.append(event)
        if number == max_tool_calls:
            reply += (
                f"\n\nYou have used all {max_tool_calls} tool calls. Reply now with the final "
                "output only: summary and data."
            )
        messages = [
            *messages,
            Message(role=Role.ASSISTANT, content=turn.model_dump_json(exclude_none=True)),
            Message(role=Role.USER, content=reply),
        ]
    return await model.generate(messages, WorkerOutput)


async def _call_tool(
    call: ToolCall,
    *,
    tools: ToolRegistry,
    usable: Sequence[str],
    number: int,
    limit: int,
    attempt: int,
    task_id: str,
) -> tuple[str, TraceEvent]:
    """Run one requested call; return the message for the model and the trace event."""
    detail: dict[str, JsonValue] = {
        "attempt": attempt,
        "call": number,
        "tool": call.tool,
        "arguments": call.arguments,
    }
    header = f"Tool {call.tool!r}, call {number} of {limit}"
    reason: str | None = None
    if call.tool not in usable:
        reason = "not_allowed"
        message = f"'{call.tool}' is not allowed for this task; allowed: {', '.join(usable)}"
    else:
        try:
            result = await tools.get(call.tool).invoke(call.arguments)
        except ToolArgumentsError as error:
            reason, message = "invalid_arguments", "; ".join(error.errors)
        except ToolError as error:
            reason, message = "tool_error", str(error)
        except Exception as error:
            logger.warning("tool %s raised %s: %s", call.tool, type(error).__name__, error)
            reason, message = "exception", f"{type(error).__name__}: {error}"
    if reason is not None:
        logger.info("tool %s refused or failed (%s): %s", call.tool, reason, message)
        detail |= {"reason": reason, "message": message}
        event = TraceEvent(node=NODE_NAME, event="tool_failed", task_id=task_id, detail=detail)
        return f"{header} failed ({reason}): {message}", event

    text = json.dumps(result, sort_keys=True, ensure_ascii=False)
    logger.info("tool %s returned %s", call.tool, text[:TRACE_RESULT_LIMIT])
    detail["result"] = result if len(text) <= TRACE_RESULT_LIMIT else text[:TRACE_RESULT_LIMIT]
    event = TraceEvent(node=NODE_NAME, event="tool_called", task_id=task_id, detail=detail)
    return f"{header} result:\n{text}", event


class WorkerNode:
    """LangGraph node wrapping :func:`run_worker_attempt` with an injected model and tools."""

    def __init__(
        self,
        model: StructuredModel,
        *,
        timeout_seconds: float,
        tools: ToolRegistry | None = None,
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}")
        if max_tool_calls < 1:
            raise ValueError(f"max_tool_calls must be at least 1, got {max_tool_calls}")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.tools = tools
        self.max_tool_calls = max_tool_calls

    async def __call__(self, state: WorkerInput) -> WorkerUpdate:
        """``state`` is this worker's own ``Send`` payload, not the graph state."""
        with log_context(node=NODE_NAME, task_id=state["task"].id, attempt=state["attempt"]):
            return await run_worker_attempt(
                state,
                model=self.model,
                timeout_seconds=self.timeout_seconds,
                tools=self.tools,
                max_tool_calls=self.max_tool_calls,
            )


def _elapsed_ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)
