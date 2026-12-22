"""``python -m orchestrator run`` against a scripted server; no language model is involved."""

import asyncio
import io
import json
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Awaitable, Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from orchestrator.cli import (
    EXIT_COMPLETE,
    EXIT_INCOMPLETE,
    EXIT_INTERRUPTED,
    EXIT_NOT_STARTED,
    EXIT_TERMINATED,
    main,
)
from orchestrator.schema import RunOutcome, StopReason, TaskStatus
from orchestrator.tracing import load_run_trace
from tests.fake_server import ClosingTransport, FakeServer, reply

type Handler = Callable[[httpx.Request], httpx.Response]
type AsyncHandler = Callable[[httpx.Request], Awaitable[httpx.Response]]


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No local .env file."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORCH_MODEL_PROVIDER", "openai_compatible")
    monkeypatch.setenv("ORCH_MODEL_NAME", "test-model")
    monkeypatch.setenv("ORCH_MODEL_BASE_URL", "http://llm.test/v1")
    monkeypatch.setenv("ORCH_MODEL_MAX_RETRIES", "0")


def run(*argv: str, handler: Handler | AsyncHandler | None = None) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(
        ["run", *argv],
        out=out,
        err=err,
        transport=httpx.MockTransport(handler or FakeServer()),
    )
    return code, out.getvalue(), err.getvalue()


class Terminal(io.StringIO):
    """Test double: a stream that says it is a terminal."""

    def isatty(self) -> bool:
        return True


def run_on_terminal(*argv: str, handler: Handler | AsyncHandler | None = None) -> tuple[int, str]:
    """Exit code and stderr of a run whose stderr is a terminal."""
    err = Terminal()
    transport = httpx.MockTransport(handler or FakeServer())
    code = main(["run", *argv], out=io.StringIO(), err=err, transport=transport)
    return code, err.getvalue()


def schema_of(request: httpx.Request) -> str | None:
    """The requested schema's name; ``None`` for the ``/models`` check."""
    if request.method == "GET":
        return None
    name: str = json.loads(request.content)["response_format"]["json_schema"]["name"]
    return name


@pytest.mark.usefixtures("configured")
def test_complete_run_prints_the_report_and_writes_the_trace(tmp_path: Path) -> None:
    path = tmp_path / "runs" / "run.json"
    code, out, err = run("  Write a short brief ", "--trace-out", str(path))

    assert (code, err) == (EXIT_COMPLETE, "")
    assert out.startswith("Objective: Write a short brief\n")
    assert "outcome:  complete" in out
    assert "brief written from facts and risks" in out
    assert f"Run trace written to {path}" in out
    trace = load_run_trace(path)
    assert trace.objective == "Write a short brief"
    assert trace.final_report is not None
    assert trace.final_report.outcome is RunOutcome.COMPLETE


@pytest.mark.usefixtures("configured")
def test_server_failing_mid_run_ends_with_a_partial_report() -> None:
    server = FakeServer()

    def handler(request: httpx.Request) -> httpx.Response:
        if schema_of(request) == "WorkerOutput" and b"Task id: risks" in request.content:
            return httpx.Response(500)
        if schema_of(request) == "Task":  # The planner is asked to replace the abandoned task.
            return httpx.Response(500)
        return server(request)

    code, out, _ = run("Write a short brief", handler=handler)

    assert code == EXIT_INCOMPLETE
    assert "outcome:  partial" in out
    assert "risks: ABANDONED" in out
    assert "ProviderUnavailableError: model endpoint unavailable after 1 attempt(s)" in out
    assert "blocked [brief]" in out


@pytest.mark.usefixtures("configured")
def test_planner_failures_are_explained_in_the_timeline() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(404)
        return httpx.Response(404, text="model 'test-model' not found")

    code, out, err = run("Write a short brief", handler=handler)

    assert code == EXIT_INCOMPLETE
    assert "plan rejected on attempt 1/2" in err
    assert "plan attempt 1 REJECTED (exception)" in out
    assert "why: ProviderRequestError: model request rejected with HTTP 404" in out
    assert "planning FAILED after 2 attempt(s)" in out
    assert "outcome:  failed" in out


@pytest.mark.usefixtures("configured")
def test_step_limit_keeps_the_work_done_so_far(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ORCH_MAX_GRAPH_STEPS", "4")  # planner, scheduler, workers, judge
    path = tmp_path / "run.json"
    code, out, err = run("Write a short brief", "--trace-out", str(path))

    assert code == EXIT_INCOMPLETE
    assert "stopped after 4 graph steps (ORCH_MAX_GRAPH_STEPS)" in err
    assert "facts attempt 1: verdict accept" in out
    assert "No final report." in out
    trace = load_run_trace(path)
    assert trace.final_report is None
    assert trace.stopped is StopReason.STEP_LIMIT
    assert set(trace.results) == {"facts", "risks"}
    assert trace.task_status["brief"] is TaskStatus.PENDING


@pytest.mark.usefixtures("configured")
def test_a_terminal_shows_one_line_per_step() -> None:
    code, err = run_on_terminal("Write a short brief")

    assert code == EXIT_COMPLETE
    assert err.splitlines() == [
        "planning",
        "step 1: planner: 3 task(s) planned",
        "step 2: scheduler: started facts, risks",
        "step 3: worker: finished facts, risks",
        "step 4: judge: 2 of 3 task(s) accepted so far",
        "step 5: scheduler: started brief",
        "step 6: worker: finished brief",
        "step 7: judge: 3 of 3 task(s) accepted so far",
        "step 8: scheduler: nothing left to run",
        "step 9: synthesizer: final report built, outcome complete",
    ]


@pytest.mark.usefixtures("configured")
def test_progress_stops_at_the_step_limit_it_is_counted_against(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ORCH_MAX_GRAPH_STEPS", "4")
    _, err = run_on_terminal("Write a short brief")
    *_, last_step, error = err.splitlines()
    assert last_step.startswith("step 4: ")
    assert "stopped after 4 graph steps" in error


@pytest.mark.usefixtures("configured")
@pytest.mark.parametrize("option", [["--verbose"], ["--log-format", "json"]])
def test_no_progress_lines_among_log_lines(option: list[str]) -> None:
    code, err = run_on_terminal("Write a short brief", *option)
    assert code == EXIT_COMPLETE
    assert "planning\n" not in err
    assert "step 1" not in err


def interrupt_at(
    schema: str | None, *, text: bytes = b"", signum: signal.Signals = signal.SIGINT
) -> AsyncHandler:
    """Answers like :class:`FakeServer`, but sends ``signum`` (Ctrl+C by default) to this process
    on the first matching request and leaves that one unanswered."""
    server = FakeServer()
    pressed = False

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal pressed
        if not pressed and schema_of(request) == schema and text in request.content:
            pressed = True
            signal.raise_signal(signum)
            await asyncio.sleep(60)
        return server(request)

    return handler


def terminate_at(schema: str | None, *, text: bytes = b"") -> AsyncHandler:
    return interrupt_at(schema, text=text, signum=signal.SIGTERM)


posix_only = pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows does not deliver SIGTERM to an event loop; raising it would end pytest",
)


@pytest.mark.usefixtures("configured")
def test_ctrl_c_keeps_the_work_done_so_far(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    handler = interrupt_at("WorkerOutput", text=b"Task id: brief")
    code, out, err = run("Write a short brief", "--trace-out", str(path), handler=handler)

    assert code == EXIT_INTERRUPTED
    assert err == "error: the run was interrupted; it is shown up to its last completed step\n"
    assert "facts attempt 1: verdict accept" in out
    assert "dispatch brief attempt 1  [pending -> running]" in out
    assert "No final report." in out
    assert f"Run trace written to {path}" in out
    trace = load_run_trace(path)
    assert trace.stopped is StopReason.INTERRUPTED
    assert trace.final_report is None
    assert set(trace.results) == {"facts", "risks"}
    assert trace.task_status["brief"] is TaskStatus.RUNNING
    assert trace.task_failures == (), "an interrupted attempt is not a failed one"


@pytest.mark.usefixtures("configured")
@pytest.mark.parametrize(
    ("schema", "results"),
    [
        ("Plan", set()),
        ("JudgeOutput", {"facts", "risks"}),
        ("SynthesisOutput", {"facts", "risks", "brief"}),
    ],
)
def test_ctrl_c_ends_the_run_in_every_model_call(
    tmp_path: Path, schema: str, results: set[str]
) -> None:
    path = tmp_path / "run.json"
    code, out, _ = run(
        "Write a short brief", "--trace-out", str(path), handler=interrupt_at(schema)
    )

    assert code == EXIT_INTERRUPTED
    assert "No final report." in out
    trace = load_run_trace(path)
    assert trace.stopped is StopReason.INTERRUPTED
    assert set(trace.results) == results
    assert trace.review_failures == ()
    assert trace.planner_failures == ()


@pytest.mark.usefixtures("configured")
def test_ctrl_c_during_the_server_check_leaves_no_trace(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    code, out, err = run(
        "Write a short brief", "--trace-out", str(path), handler=interrupt_at(None)
    )

    assert (code, out) == (EXIT_INTERRUPTED, "")
    assert err == "error: interrupted before the run started\n"
    assert not path.exists()


@posix_only
@pytest.mark.usefixtures("configured")
def test_sigterm_keeps_the_work_done_so_far(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    handler = terminate_at("WorkerOutput", text=b"Task id: brief")
    code, out, err = run("Write a short brief", "--trace-out", str(path), handler=handler)

    assert code == EXIT_TERMINATED
    assert err == (
        "error: the run was stopped by SIGTERM; it is shown up to its last completed step\n"
    )
    assert "facts attempt 1: verdict accept" in out
    assert "No final report." in out
    trace = load_run_trace(path)
    assert trace.stopped is StopReason.INTERRUPTED
    assert set(trace.results) == {"facts", "risks"}
    assert trace.task_status["brief"] is TaskStatus.RUNNING
    assert trace.task_failures == ()


@posix_only
@pytest.mark.usefixtures("configured")
def test_sigterm_during_the_server_check_leaves_no_trace(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    code, out, err = run(
        "Write a short brief", "--trace-out", str(path), handler=terminate_at(None)
    )

    assert (code, out) == (EXIT_TERMINATED, "")
    assert err == "error: stopped by SIGTERM before the run started\n"
    assert not path.exists()


@posix_only
@pytest.mark.usefixtures("configured")
def test_the_sigterm_handler_is_removed_after_the_run() -> None:
    before = signal.getsignal(signal.SIGTERM)
    assert run("Write a short brief")[0] == EXIT_COMPLETE
    assert signal.getsignal(signal.SIGTERM) == before


@pytest.mark.usefixtures("configured")
def test_ctrl_c_is_still_reported_when_the_trace_cannot_be_written(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("", encoding="utf-8")
    path = tmp_path / "file" / "run.json"
    code, _, err = run(
        "Write a short brief", "--trace-out", str(path), handler=interrupt_at("JudgeOutput")
    )

    assert code == EXIT_INTERRUPTED
    assert "the run was interrupted" in err
    assert "could not write the run trace" in err


def _failing_worker(request: httpx.Request) -> httpx.Response:
    if schema_of(request) == "WorkerOutput":
        return httpx.Response(500)
    return FakeServer()(request)


@pytest.mark.usefixtures("configured")
@pytest.mark.parametrize(
    ("handler", "max_steps", "code"),
    [
        pytest.param(FakeServer(), None, EXIT_COMPLETE, id="complete"),
        pytest.param(_failing_worker, None, EXIT_INCOMPLETE, id="failed-workers"),
        pytest.param(FakeServer(), "4", EXIT_INCOMPLETE, id="step-limit"),
        pytest.param(interrupt_at("WorkerOutput"), None, EXIT_INTERRUPTED, id="ctrl-c-in-run"),
        pytest.param(interrupt_at(None), None, EXIT_INTERRUPTED, id="ctrl-c-in-check"),
        pytest.param(
            terminate_at("JudgeOutput"), None, EXIT_TERMINATED, id="sigterm", marks=posix_only
        ),
        pytest.param(lambda _: httpx.Response(503), None, EXIT_NOT_STARTED, id="server-down"),
    ],
)
def test_every_run_closes_its_http_client_once(
    monkeypatch: pytest.MonkeyPatch,
    handler: Handler | AsyncHandler,
    max_steps: str | None,
    code: int,
) -> None:
    if max_steps is not None:
        monkeypatch.setenv("ORCH_MAX_GRAPH_STEPS", max_steps)
    transport = ClosingTransport(handler)
    result = main(
        ["run", "Write a short brief"], out=io.StringIO(), err=io.StringIO(), transport=transport
    )
    assert result == code
    assert transport.closes == 1


@pytest.mark.usefixtures("configured")
def test_unlisted_model_is_only_a_warning() -> None:
    server = FakeServer()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "test-model:latest"}]})
        return server(request)

    code, _, err = run("Write a short brief", handler=handler)
    assert code == EXIT_COMPLETE
    assert "does not list model 'test-model'; it lists: test-model:latest" in err


def _refuse(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


@pytest.mark.usefixtures("configured")
@pytest.mark.parametrize(
    ("handler", "message"),
    [
        (_refuse, "ConnectError: connection refused"),
        (lambda _: httpx.Response(503), "HTTP 503"),
        (lambda _: httpx.Response(401, text="bad key"), "HTTP 401: bad key"),
    ],
)
def test_unusable_server_stops_before_the_run(handler: Handler, message: str) -> None:
    code, out, err = run("Write a short brief", handler=handler)
    assert (code, out) == (EXIT_NOT_STARTED, "")
    assert "http://llm.test/v1 is not usable" in err
    assert message in err


def test_scripted_provider_is_refused_with_instructions() -> None:
    code, out, err = run("Write a short brief")
    assert (code, out) == (EXIT_NOT_STARTED, "")
    assert "ORCH_MODEL_PROVIDER=openai_compatible" in err


def test_invalid_settings_do_not_echo_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORCH_MODEL_PROVIDER", "openai_compatible")
    monkeypatch.setenv("ORCH_MODEL_API_KEY", "test-key-not-real")
    code, _, err = run("Write a short brief")
    assert code == EXIT_NOT_STARTED
    assert "ORCH_MODEL_NAME" in err
    assert "test-key-not-real" not in err


@pytest.mark.usefixtures("configured")
def test_unusable_arguments_are_refused_before_any_request(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    for argv, message in [
        (["   "], "must not be empty"),
        (["x", "--trace-out", str(tmp_path)], "is a directory"),
    ]:
        code, out, err = run(*argv, handler=handler)
        assert (code, out) == (EXIT_NOT_STARTED, "")
        assert message in err


@pytest.mark.usefixtures("configured")
def test_unwritable_trace_still_prints_the_report(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("", encoding="utf-8")
    code, out, err = run("Write a short brief", "--trace-out", str(tmp_path / "file" / "run.json"))
    assert code == EXIT_INCOMPLETE
    assert "outcome:  complete" in out
    assert "could not write the run trace" in err


@pytest.mark.usefixtures("configured")
def test_output_survives_a_stream_that_cannot_encode_the_answer() -> None:
    server = FakeServer()

    def handler(request: httpx.Request) -> httpx.Response:
        if schema_of(request) == "SynthesisOutput":
            return reply(json.dumps({"summary": "cost \u2265 5 \u4e07"}))
        return server(request)

    raw = io.BytesIO()
    out = io.TextIOWrapper(raw, encoding="cp1252")
    code = main(
        ["run", "Write a short brief"],
        out=out,
        err=io.StringIO(),
        transport=httpx.MockTransport(handler),
    )
    out.flush()
    assert code == EXIT_COMPLETE
    assert b"cost \\u2265 5 \\u4e07" in raw.getvalue()


@pytest.mark.usefixtures("configured")
def test_json_log_format_makes_every_stderr_line_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ORCH_MAX_GRAPH_STEPS", "4")  # Stops early, so the CLI reports an error too.
    path = tmp_path / "run.json"
    server = FakeServer()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "another"}]})
        return server(request)

    code, out, err = run(
        "Write a short brief", "--log-format", "json", "-v", "--trace-out", str(path),
        handler=handler,
    )  # fmt: skip

    assert code == EXIT_INCOMPLETE
    assert out.startswith("Objective: Write a short brief\n")
    entries = [json.loads(line) for line in err.splitlines()]
    assert entries[0]["level"] == "warning"
    assert "does not list model" in entries[0]["message"]
    assert entries[-1]["level"] == "error"
    assert "stopped after 4 graph steps" in entries[-1]["message"]
    run_ids = {entry["run_id"] for entry in entries if "run_id" in entry}
    assert run_ids == {load_run_trace(path).run_id}


def test_json_log_format_covers_refusals() -> None:
    code, _, err = run("Write a short brief", "--log-format", "json")
    assert code == EXIT_NOT_STARTED
    entry = json.loads(err)
    assert (entry["level"], entry["logger"]) == ("error", "orchestrator.cli")
    assert "ORCH_MODEL_PROVIDER=openai_compatible" in entry["message"]


@pytest.fixture
def http_server() -> Iterator[str]:
    """:class:`FakeServer` behind a real socket on 127.0.0.1; yields its base URL."""
    fake = FakeServer()

    class RequestHandler(BaseHTTPRequestHandler):
        def _answer(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            response = fake(
                httpx.Request(self.command, f"http://llm.test{self.path}", content=body)
            )
            self.send_response(response.status_code)
            self.send_header("Content-Length", str(len(response.content)))
            self.end_headers()
            self.wfile.write(response.content)

        do_GET = do_POST = _answer  # noqa: N815

        def log_message(self, format: str, *args: object) -> None:
            """Keep the test output clean."""

    server = ThreadingHTTPServer(("127.0.0.1", 0), RequestHandler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_module_runs_an_objective_over_real_http(http_server: str, tmp_path: Path) -> None:
    env = {
        **os.environ,
        "ORCH_MODEL_PROVIDER": "openai_compatible",
        "ORCH_MODEL_NAME": "test-model",
        "ORCH_MODEL_BASE_URL": http_server,
        "NO_PROXY": "127.0.0.1",
    }
    completed = subprocess.run(
        [sys.executable, "-m", "orchestrator", "run", "Write a short brief", "--verbose"],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
        env=env,
        timeout=60,
    )
    assert completed.returncode == EXIT_COMPLETE, completed.stderr
    assert "outcome:  complete" in completed.stdout
    assert "INFO orchestrator.planning.planner: plan accepted on attempt 1" in completed.stderr
    assert "Traceback" not in completed.stderr


@pytest.fixture
def hanging_server() -> Iterator[tuple[str, threading.Event]]:
    """Like ``http_server``, but the worker call for task ``brief`` never gets an answer.

    Yields the base URL and an event set once that call has arrived, so a test knows the run is
    in progress before it sends a signal.
    """
    fake = FakeServer()
    arrived, release = threading.Event(), threading.Event()

    class RequestHandler(BaseHTTPRequestHandler):
        def _answer(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if b"Task id: brief" in body and b"WorkerOutput" in body:
                arrived.set()
                release.wait(timeout=60)
                return
            response = fake(
                httpx.Request(self.command, f"http://llm.test{self.path}", content=body)
            )
            self.send_response(response.status_code)
            self.send_header("Content-Length", str(len(response.content)))
            self.end_headers()
            self.wfile.write(response.content)

        do_GET = do_POST = _answer  # noqa: N815

        def log_message(self, format: str, *args: object) -> None:
            """Keep the test output clean."""

    server = ThreadingHTTPServer(("127.0.0.1", 0), RequestHandler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", arrived
    finally:
        release.set()
        server.shutdown()
        thread.join()
        server.server_close()


@posix_only
def test_sigterm_to_the_process_prints_and_traces_the_run(
    hanging_server: tuple[str, threading.Event], tmp_path: Path
) -> None:
    """What ``docker stop`` does: SIGTERM to the process, which must still report its work."""
    url, arrived = hanging_server
    path = tmp_path / "run.json"
    env = {
        **os.environ,
        "ORCH_MODEL_PROVIDER": "openai_compatible",
        "ORCH_MODEL_NAME": "test-model",
        "ORCH_MODEL_BASE_URL": url,
        "NO_PROXY": "127.0.0.1",
    }
    command = ["-m", "orchestrator", "run", "Write a short brief", "--trace-out", str(path)]
    process = subprocess.Popen(
        [sys.executable, *command],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=tmp_path,
        env=env,
    )
    try:
        assert arrived.wait(timeout=60), "the run never reached the brief task"
        process.send_signal(signal.SIGTERM)
        out, err = process.communicate(timeout=30)
    finally:
        process.kill()

    assert process.returncode == EXIT_TERMINATED, err
    assert "the run was stopped by SIGTERM" in err
    assert "Traceback" not in err
    assert "No final report." in out
    trace = load_run_trace(path)
    assert trace.stopped is StopReason.INTERRUPTED
    assert set(trace.results) == {"facts", "risks"}
