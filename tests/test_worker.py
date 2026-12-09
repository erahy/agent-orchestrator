"""The worker wrapper in isolation: every outcome of one attempt becomes a state update."""

import asyncio
import json

import pytest

from orchestrator.providers import Delayed, Message, Role, ScriptedModel, ScriptedResponse
from orchestrator.schema import FailureKind, Task, TaskStatus, WorkerResult
from orchestrator.workers import (
    WorkerInput,
    WorkerNode,
    WorkerUpdate,
    run_worker_attempt,
    task_script_key,
    worker_messages,
)

TIMEOUT = 0.1

TASK = Task(
    id="summarize",
    title="Summarize",
    instructions="Summarize the research.",
    depends_on=("research",),
    required_tools=("search",),
)
UPSTREAM = {
    "research": WorkerResult(
        task_id="research", attempt=1, summary="three sources", data={"count": 3}
    )
}


def payload(attempt: int = 1) -> WorkerInput:
    return WorkerInput(task=TASK, attempt=attempt, upstream=UPSTREAM, feedback=())


def attempt(
    response: ScriptedResponse, *, attempt: int = 1, timeout: float = TIMEOUT
) -> tuple[WorkerUpdate, ScriptedModel]:
    model = ScriptedModel([response])
    update = asyncio.run(run_worker_attempt(payload(attempt), model=model, timeout_seconds=timeout))
    return update, model


def test_success_records_result_with_attempt_and_status() -> None:
    update, model = attempt({"summary": "short summary", "data": {"words": 40}}, attempt=2)

    assert update["task_status"] == {"summarize": TaskStatus.SUCCEEDED}
    assert update["results"] == {
        "summarize": WorkerResult(
            task_id="summarize", attempt=2, summary="short summary", data={"words": 40}
        )
    }
    assert update["task_failures"] == []
    assert [e.event for e in update["trace"]] == ["attempt_started", "attempt_succeeded"]
    assert update["trace"][0].detail["upstream"] == ["research"]
    assert update["trace"][0].detail["tools"] == ["search"]
    assert model.calls[0].schema_name == "WorkerOutput"


def test_prompt_carries_task_tools_and_only_the_given_upstream_results() -> None:
    system, user = worker_messages(payload())
    assert system.role is Role.SYSTEM
    assert user.content.startswith("Task id: summarize\n")
    assert "Summarize the research." in user.content
    assert "Allowed tools: search" in user.content
    upstream_json = user.content.split("Upstream results:\n", 1)[1]
    assert json.loads(upstream_json) == {
        "research": {"summary": "three sources", "data": {"count": 3}}
    }


def test_prompt_without_tools_or_upstream() -> None:
    bare = Task(id="solo", title="Solo", instructions="Do it.")
    _, user = worker_messages(WorkerInput(task=bare, attempt=1, upstream={}, feedback=()))
    assert "Allowed tools: none" in user.content
    assert user.content.endswith("Upstream results:\nnone")
    assert "Reviewer feedback" not in user.content


def test_revision_prompt_lists_the_judges_feedback() -> None:
    revision = WorkerInput(
        task=TASK, attempt=2, upstream=UPSTREAM, feedback=("cite sources", "too long")
    )
    _, user = worker_messages(revision)
    assert user.content.endswith(
        "Reviewer feedback on the previous attempt:\n- cite sources\n- too long"
    )
    assert task_script_key(worker_messages(revision), "WorkerOutput") == "summarize"


def test_model_output_cannot_claim_task_id_or_attempt() -> None:
    update, _ = attempt({"summary": "x", "task_id": "other", "attempt": 9})
    [failure] = update["task_failures"]
    assert failure.kind is FailureKind.INVALID_OUTPUT
    assert update["results"] == {}


def test_provider_exception_becomes_failure() -> None:
    update, _ = attempt(ConnectionError("provider unreachable"))

    assert update["task_status"] == {"summarize": TaskStatus.FAILED}
    assert update["results"] == {}
    [failure] = update["task_failures"]
    assert failure.task_id == "summarize"
    assert failure.attempt == 1
    assert failure.kind is FailureKind.EXCEPTION
    assert failure.error_type == "ConnectionError"
    assert failure.message == "provider unreachable"
    assert [e.event for e in update["trace"]] == ["attempt_started", "attempt_failed"]
    assert update["trace"][1].detail["kind"] == "exception"
    assert update["trace"][1].detail["message"] == "provider unreachable"


def test_slow_model_times_out() -> None:
    update, _ = attempt(Delayed(5.0, {"summary": "too late"}), timeout=0.05)

    assert update["task_status"] == {"summarize": TaskStatus.FAILED}
    [failure] = update["task_failures"]
    assert failure.kind is FailureKind.TIMEOUT
    assert failure.error_type == "TimeoutError"
    assert failure.message == "no response within 0.05s"
    elapsed_ms = update["trace"][1].detail["elapsed_ms"]
    assert isinstance(elapsed_ms, int)
    assert elapsed_ms < 1000


def test_provider_raised_timeout_error_is_an_exception_not_a_timeout() -> None:
    update, _ = attempt(TimeoutError("upstream read timed out"))
    [failure] = update["task_failures"]
    assert failure.kind is FailureKind.EXCEPTION
    assert failure.error_type == "TimeoutError"


@pytest.mark.parametrize(
    "response",
    ["{not json", {"summary": ""}, {"data": {}}, {"summary": "ok", "extra": 1}],
    ids=["malformed-json", "blank-summary", "missing-summary", "unknown-field"],
)
def test_invalid_output_becomes_failure(response: ScriptedResponse) -> None:
    update, _ = attempt(response)
    [failure] = update["task_failures"]
    assert failure.kind is FailureKind.INVALID_OUTPUT
    assert failure.error_type == "InvalidModelOutputError"
    assert "WorkerOutput" in failure.message
    assert update["task_status"] == {"summarize": TaskStatus.FAILED}


def test_script_key_reads_task_id_from_worker_prompt() -> None:
    assert task_script_key(worker_messages(payload()), "WorkerOutput") == "summarize"


def test_script_key_rejects_non_worker_requests() -> None:
    with pytest.raises(ValueError, match="not a task request"):
        task_script_key([Message(role=Role.USER, content="Objective: x")], "Plan")


@pytest.mark.parametrize("timeout", [0, -1])
def test_timeout_must_be_positive(timeout: float) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        WorkerNode(ScriptedModel([]), timeout_seconds=timeout)
    with pytest.raises(ValueError, match="must be positive"):
        asyncio.run(run_worker_attempt(payload(), model=ScriptedModel([]), timeout_seconds=timeout))
