"""``run`` and ``show`` as two processes, with a worker that fails for good, over real HTTP.

The server replays prepared replies (:class:`ReassigningServer`); no language model is involved.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from orchestrator.cli import EXIT_COMPLETE, EXIT_INCOMPLETE
from orchestrator.schema import FailureKind, RunOutcome, TaskStatus, Verdict
from orchestrator.tracing import RunTrace, load_run_trace
from tests.fake_server import ReassigningServer, serve


def orchestrator(*argv: str, cwd: Path, **settings: str) -> subprocess.CompletedProcess[str]:
    """The command in its own process, with no ``ORCH_*`` variable but ``settings``."""
    inherited = {name: value for name, value in os.environ.items() if name[:5] != "ORCH_"}
    return subprocess.run(
        [sys.executable, "-m", "orchestrator", *argv],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        cwd=cwd,
        env={**inherited, "NO_PROXY": "127.0.0.1", **settings},
        timeout=60,
    )


def run_and_show(
    server: ReassigningServer, folder: Path, **settings: str
) -> tuple[subprocess.CompletedProcess[str], RunTrace]:
    """The finished ``run`` and its trace, after checking that ``show`` prints the same run."""
    path = folder / "run.json"
    with serve(server) as url:
        done = orchestrator(
            "run",
            "Write a short brief",
            "--trace-out",
            str(path),
            cwd=folder,
            ORCH_MODEL_PROVIDER="openai_compatible",
            ORCH_MODEL_NAME="test-model",
            ORCH_MODEL_BASE_URL=url,
            ORCH_MODEL_MAX_RETRIES="0",
            ORCH_MAX_TASK_RETRIES="1",
            **settings,
        )
    assert "Traceback" not in done.stderr

    shown = orchestrator("show", str(path), cwd=folder)
    assert (shown.returncode, shown.stderr) == (EXIT_COMPLETE, "")
    assert shown.stdout == done.stdout.removesuffix(f"\nRun trace written to {path}\n")
    return done, load_run_trace(path)


@pytest.fixture
def server() -> ReassigningServer:
    return ReassigningServer()


def test_a_task_that_keeps_failing_is_replaced_and_the_run_completes(
    server: ReassigningServer, tmp_path: Path
) -> None:
    done, trace = run_and_show(server, tmp_path)

    assert done.returncode == EXIT_COMPLETE, done.stderr
    assert "facts: REASSIGNED to new task archive" in done.stdout
    assert [(f.task_id, f.attempt, f.kind) for f in trace.task_failures] == [
        ("facts", 1, FailureKind.EXCEPTION),
        ("facts", 2, FailureKind.INVALID_OUTPUT),
    ]
    assert trace.task_status == {
        "facts": TaskStatus.ABANDONED,
        "archive": TaskStatus.SUCCEEDED,
        "risks": TaskStatus.SUCCEEDED,
        "brief": TaskStatus.SUCCEEDED,
    }
    assert {task: verdict.decision for task, verdict in trace.verdicts.items()} == {
        "archive": Verdict.ACCEPT,
        "risks": Verdict.ACCEPT,
        "brief": Verdict.ACCEPT,
    }
    assert trace.results["archive"].attempt == 2
    assert trace.final_report is not None
    assert trace.final_report.outcome is RunOutcome.COMPLETE

    sent = {(schema, task): messages for schema, task, messages in server.requests}
    assert "name the source" in sent["WorkerOutput", "archive"][-1].content
    brief = sent["WorkerOutput", "brief"][-1].content
    assert "archive done" in brief
    assert "risks done" in brief


def test_without_a_replacement_the_run_ends_partial_and_says_what_is_missing(
    server: ReassigningServer, tmp_path: Path
) -> None:
    done, trace = run_and_show(server, tmp_path, ORCH_MAX_REASSIGNMENTS="0")

    assert done.returncode == EXIT_INCOMPLETE
    assert trace.final_report is not None
    assert trace.final_report.outcome is RunOutcome.PARTIAL
    assert {issue.task_id for issue in trace.final_report.unresolved} == {"facts", "brief"}
    assert "Task" not in {schema for schema, _, _ in server.requests}
    assert ("WorkerOutput", "brief") not in {seen[:2] for seen in server.requests}
