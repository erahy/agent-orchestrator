"""``python -m orchestrator show``: a saved run trace printed as the run printed it."""

import asyncio
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from orchestrator.cli import EXIT_COMPLETE, EXIT_NOT_STARTED, main
from orchestrator.demo import run_demo
from orchestrator.demo_scenarios import RECOVERY, SCENARIOS, DemoScenario
from orchestrator.schema import StopReason
from orchestrator.timeline import render_timeline
from orchestrator.tracing import build_run_trace, load_run_trace, restore_state, write_run_trace
from tests.fake_server import FakeServer
from tests.test_cli import AsyncHandler, Handler, interrupt_at


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No local .env file."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture(scope="module")
def saved(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("trace") / "run.json"
    write_run_trace(asyncio.run(run_demo(RECOVERY)), path)
    return path


def show(path: Path) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    return main(["show", str(path)], out=out, err=err), out.getvalue(), err.getvalue()


def edited(saved: Path, target: Path, **changes: Any) -> Path:
    document = json.loads(saved.read_text(encoding="utf-8"))
    target.write_text(json.dumps({**document, **changes}), encoding="utf-8")
    return target


@pytest.mark.parametrize("scenario", SCENARIOS.values(), ids=lambda s: s.name)
def test_a_saved_demo_run_is_shown_as_the_run_printed_it(
    scenario: DemoScenario, tmp_path: Path
) -> None:
    state = asyncio.run(run_demo(scenario))
    path = tmp_path / "run.json"
    write_run_trace(state, path)

    assert show(path) == (EXIT_COMPLETE, render_timeline(state) + "\n", "")


def test_restoring_the_state_loses_nothing_the_trace_holds(saved: Path) -> None:
    trace = load_run_trace(saved)
    with_id = trace.model_copy(update={"run_id": "run-1"})
    assert "run_id" not in restore_state(trace)
    assert build_run_trace(restore_state(trace)) == trace
    assert build_run_trace(restore_state(with_id)) == with_id


@pytest.mark.parametrize("ending", ["interrupted", "step limit"])
def test_a_run_that_stopped_early_is_shown_with_the_reason(
    ending: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ORCH_MODEL_PROVIDER", "openai_compatible")
    monkeypatch.setenv("ORCH_MODEL_NAME", "test-model")
    monkeypatch.setenv("ORCH_MODEL_BASE_URL", "http://llm.test/v1")
    handler: Handler | AsyncHandler = FakeServer()
    if ending == "step limit":
        monkeypatch.setenv("ORCH_MAX_GRAPH_STEPS", "4")
    else:
        handler = interrupt_at("WorkerOutput", text=b"Task id: brief")

    path, out = tmp_path / "run.json", io.StringIO()
    main(
        ["run", "Write a short brief", "--trace-out", str(path)],
        out=out,
        err=io.StringIO(),
        transport=httpx.MockTransport(handler),
    )
    printed = out.getvalue().removesuffix(f"\nRun trace written to {path}\n")

    code, shown, err = show(path)

    assert (code, shown) == (EXIT_COMPLETE, printed)
    assert "No final report." in shown
    assert load_run_trace(path).stopped in (StopReason.INTERRUPTED, StopReason.STEP_LIMIT)
    reason = {
        "interrupted": "it was interrupted",
        "step limit": "it reached its limit of graph steps",
    }[ending]
    assert err == f"note: this run did not finish: {reason}\n"


def test_files_that_are_not_a_readable_trace_are_refused_in_one_line(
    saved: Path, tmp_path: Path
) -> None:
    truncated = tmp_path / "truncated.json"
    truncated.write_bytes(saved.read_bytes()[:500])
    trace = json.loads(saved.read_text(encoding="utf-8"))["trace"]
    without_detail = [{**event, "detail": {}} for event in trace]
    cases = {
        tmp_path / "missing.json": "missing.json",
        tmp_path: "cannot read the run trace",
        truncated: "not UTF-8 JSON",
        edited(saved, tmp_path / "newer.json", schema_version=99): "schema_version 99",
        edited(saved, tmp_path / "wrong.json", objective=""): "not a valid run trace: objective",
        edited(saved, tmp_path / "edited.json", trace=without_detail): "missing or unknown detail",
    }
    for path, message in cases.items():
        code, out, err = show(path)
        assert (code, out) == (EXIT_NOT_STARTED, ""), path
        assert err.startswith("error: "), path
        assert message in err, path
        assert err.count("\n") == 1, path


def test_the_module_shows_a_file_without_any_settings(saved: Path) -> None:
    done = subprocess.run(
        [sys.executable, "-m", "orchestrator", "show", str(saved)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert (done.returncode, done.stderr) == (EXIT_COMPLETE, "")
    assert "prices: REASSIGNED to new task quotes" in done.stdout
