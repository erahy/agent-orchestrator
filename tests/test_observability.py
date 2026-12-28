"""Log context and formats, including graph runs with parallel workers."""

import asyncio
import io
import json
import logging
from typing import Any

import httpx
import pytest

from orchestrator.config import OrchestratorSettings
from orchestrator.graph import build_graph, run_objective
from orchestrator.observability import log_context, logging_to
from orchestrator.providers import OpenAICompatibleModel
from tests.fake_server import FakeServer

logger = logging.getLogger("orchestrator.tests")


def json_lines(stream: io.StringIO) -> list[dict[str, Any]]:
    return [json.loads(line) for line in stream.getvalue().splitlines()]


def test_json_lines_carry_the_message_and_the_context() -> None:
    stream = io.StringIO()
    with (
        logging_to(stream, log_format="json", level=logging.INFO),
        log_context(run_id="r1", node="worker"),
        log_context(task_id="facts", attempt=2),
    ):
        logger.info("half way: %d%%", 50)

    [entry] = json_lines(stream)
    assert entry.pop("timestamp").endswith("+00:00")
    assert entry == {
        "level": "info",
        "logger": "orchestrator.tests",
        "message": "half way: 50%",
        "run_id": "r1",
        "node": "worker",
        "task_id": "facts",
        "attempt": 2,
    }


def test_context_ends_with_its_block() -> None:
    stream = io.StringIO()
    with logging_to(stream, log_format="json", level=logging.INFO):
        with log_context(task_id="facts"):
            pass
        logger.info("outside")
    assert "task_id" not in json_lines(stream)[0]


def test_a_context_field_cannot_replace_a_standard_one() -> None:
    stream = io.StringIO()
    with (
        logging_to(stream, log_format="json", level=logging.INFO),
        log_context(message="forged"),
    ):
        logger.info("real")
    assert json_lines(stream)[0]["message"] == "real"


def test_an_exception_stays_on_one_json_line() -> None:
    stream = io.StringIO()
    with logging_to(stream, log_format="json", level=logging.INFO):
        try:
            raise ValueError("boom")
        except ValueError:
            logger.exception("it broke")
    [entry] = json_lines(stream)
    assert "ValueError: boom" in entry["exception"]


def test_text_lines_name_the_node_and_task_but_not_the_run() -> None:
    stream = io.StringIO()
    with logging_to(stream, log_format="text", level=logging.INFO):
        logger.info("no context")
        with log_context(run_id="r1", node="worker", task_id="facts", attempt=1):
            logger.warning("slow")
    assert stream.getvalue().splitlines() == [
        "INFO orchestrator.tests: no context",
        "WARNING orchestrator.tests: slow [node=worker task_id=facts attempt=1]",
    ]


def test_logging_setup_is_undone_afterwards() -> None:
    root, package = logging.getLogger(), logging.getLogger("orchestrator")
    before = (list(root.handlers), package.level)
    stream = io.StringIO()
    with logging_to(stream, log_format="text", level=logging.DEBUG):
        assert package.level == logging.DEBUG
    logger.warning("after")
    assert (list(root.handlers), package.level) == before
    assert stream.getvalue() == ""


def test_retry_warnings_of_parallel_calls_name_their_own_task() -> None:
    """Each task's first worker call and first review fail once, all of them at the same time."""
    server = FakeServer()
    refused: set[tuple[str, str]] = set()

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        schema = body["response_format"]["json_schema"]["name"]
        user = next(m["content"] for m in body["messages"] if m["role"] == "user")
        first_line = user.partition("\n")[0]
        if schema in ("WorkerOutput", "JudgeOutput") and (schema, first_line) not in refused:
            refused.add((schema, first_line))
            task_id = first_line.removeprefix("Task id: ")
            # Retry-After differs per task, so the message itself tells whose warning it is.
            seconds = {"facts": "0.01", "risks": "0.02", "brief": "0.03"}[task_id]
            return httpx.Response(503, headers={"Retry-After": seconds})
        return server(request)

    settings = OrchestratorSettings(
        _env_file=None,
        model_provider="openai_compatible",
        model_name="test-model",
        model_base_url="http://llm.test/v1",
        model_max_retries=1,
    )
    both_waiting = asyncio.Barrier(2)
    calls = 0

    async def sleep(_: float) -> None:
        """Holds the first two retries until both have logged, so their contexts overlap."""
        nonlocal calls
        calls += 1
        if calls <= 2:
            await asyncio.wait_for(both_waiting.wait(), timeout=5)

    model = OpenAICompatibleModel(
        model="test-model",
        base_url="http://llm.test/v1",
        max_retries=1,
        retry_base_delay_seconds=0.001,
        transport=httpx.MockTransport(handler),
        sleep=sleep,
    )
    stream = io.StringIO()
    with logging_to(stream, log_format="json", level=logging.INFO):
        run = asyncio.run(run_objective(build_graph(model, settings), "Write a brief", settings))

    lines = json_lines(stream)
    assert {line["run_id"] for line in lines} == {run.state["run_id"]}
    retries = [line for line in lines if "request failed (HTTP 503)" in line["message"]]
    delays = {"facts": "0.01s", "risks": "0.02s", "brief": "0.03s"}
    assert all(line["message"].endswith(delays[line["task_id"]]) for line in retries)
    assert sorted((line["node"], line["task_id"]) for line in retries) == sorted(
        (node, task_id) for node in ("worker", "judge") for task_id in delays
    )
    assert {line["node"] for line in lines} == {
        "planner",
        "scheduler",
        "worker",
        "judge",
        "synthesizer",
    }
    verdicts = [line for line in lines if line["message"].endswith(": accept")]
    assert [line["task_id"] for line in verdicts] == ["facts", "risks", "brief"]


def test_reassignment_lines_name_the_abandoned_task() -> None:
    server = FakeServer()

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        schema = body["response_format"]["json_schema"]["name"]
        risks = schema == "WorkerOutput" and b"Task id: risks" in request.content
        if risks or schema == "Task":  # "Task" asks for the replacement of an abandoned task.
            return httpx.Response(400, text="refused")
        return server(request)

    settings = OrchestratorSettings(_env_file=None, max_task_retries=0)
    model = OpenAICompatibleModel(
        model="test-model",
        base_url="http://llm.test/v1",
        transport=httpx.MockTransport(handler),
    )
    stream = io.StringIO()
    with logging_to(stream, log_format="json", level=logging.INFO):
        asyncio.run(run_objective(build_graph(model, settings), "Write a brief", settings))

    lines = [entry for entry in json_lines(stream) if entry["node"] == "reassign"]
    assert {line["task_id"] for line in lines} == {"risks"}
    first, second, ended = (line["message"] for line in lines)
    assert "unusable on try 1/2: exception: ProviderRequestError" in first
    assert "unusable on try 2/2: exception: ProviderRequestError" in second
    assert ended == "reassignment of risks failed after 2 attempt(s)"


def test_each_run_gets_its_own_id(settings: OrchestratorSettings) -> None:
    def new_run() -> str:
        model = OpenAICompatibleModel(
            model="test-model",
            base_url="http://llm.test/v1",
            transport=httpx.MockTransport(FakeServer()),
        )
        run = asyncio.run(run_objective(build_graph(model, settings), "Write a brief", settings))
        return run.state["run_id"]

    assert new_run() != new_run()


def test_unknown_log_format_is_rejected() -> None:
    with (
        pytest.raises(ValueError, match="xml"),
        logging_to(io.StringIO(), log_format="xml", level=logging.INFO),  # type: ignore[arg-type]
    ):
        pass
