"""Worker agent: runs one attempt of one task and turns every outcome into a state update.

A worker receives only its own payload (:class:`WorkerInput`): the task, which carries the tools
it may use, its attempt number and the results of the upstream tasks it is allowed to read. It
never sees the rest of the graph state.

Each attempt runs under a hard wall-clock budget. A provider exception, a timeout and output
that does not validate as :class:`WorkerOutput` each become a :class:`TaskFailure` with status
``failed``; the worker never raises for them, so one bad task cannot crash the run.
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
    TraceEvent,
    WorkerOutput,
    WorkerResult,
)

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


def worker_messages(payload: WorkerInput) -> list[Message]:
    task = payload["task"]
    tools = ", ".join(task.required_tools) if task.required_tools else "none"
    upstream = {
        task_id: result.model_dump(mode="json", include={"summary", "data"})
        for task_id, result in payload["upstream"].items()
    }
    upstream_text = json.dumps(upstream, indent=2, sort_keys=True) if upstream else "none"
    content = (
        f"{TASK_ID_PREFIX}{task.id}\n"
        f"Title: {task.title}\n\n"
        f"Instructions:\n{task.instructions}\n\n"
        f"Allowed tools: {tools}\n\n"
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


async def run_worker_attempt(
    payload: WorkerInput, *, model: StructuredModel, timeout_seconds: float
) -> WorkerUpdate:
    if timeout_seconds <= 0:
        raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}")

    task, attempt = payload["task"], payload["attempt"]
    started = TraceEvent(
        node=NODE_NAME,
        event="attempt_started",
        task_id=task.id,
        detail={
            "attempt": attempt,
            "model": model.name,
            "timeout_seconds": timeout_seconds,
            "tools": list(task.required_tools),
            "upstream": list(payload["upstream"]),
            "feedback": list(payload["feedback"]),
        },
    )
    clock = time.perf_counter()
    deadline = asyncio.timeout(timeout_seconds)
    kind: FailureKind
    try:
        async with deadline:
            output = await model.generate(worker_messages(payload), WorkerOutput)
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
            TraceEvent(node=NODE_NAME, event="attempt_failed", task_id=task.id, detail=detail),
        ],
    )


class WorkerNode:
    """LangGraph node wrapping :func:`run_worker_attempt` with an injected model."""

    def __init__(self, model: StructuredModel, *, timeout_seconds: float) -> None:
        if timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}")
        self.model = model
        self.timeout_seconds = timeout_seconds

    async def __call__(self, state: WorkerInput) -> WorkerUpdate:
        """``state`` is this worker's own ``Send`` payload, not the graph state."""
        with log_context(node=NODE_NAME, task_id=state["task"].id, attempt=state["attempt"]):
            return await run_worker_attempt(
                state, model=self.model, timeout_seconds=self.timeout_seconds
            )


def _elapsed_ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)
