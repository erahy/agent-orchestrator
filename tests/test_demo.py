"""The deterministic failure demo (``python -m orchestrator.demo``)."""

import asyncio
import subprocess
import sys
from pathlib import Path

import pytest

from orchestrator.demo import demo_settings, ordered_trace, render_timeline, run_demo
from orchestrator.schema import FailureKind, TaskStatus, Verdict
from orchestrator.state import OrchestratorState

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def demo_state() -> OrchestratorState:
    return asyncio.run(run_demo())


def test_trace_is_the_scripted_sequence_of_events(demo_state: OrchestratorState) -> None:
    assert [(e.node, e.event, e.task_id) for e in ordered_trace(demo_state)] == [
        ("planner", "planning_started", None),
        ("planner", "plan_accepted", None),
        ("scheduler", "task_dispatched", "sources"),
        ("scheduler", "task_dispatched", "prices"),
        ("scheduler", "task_dispatched", "figures"),
        ("worker", "attempt_started", "sources"),
        ("worker", "attempt_failed", "sources"),
        ("worker", "attempt_started", "prices"),
        ("worker", "attempt_failed", "prices"),
        ("worker", "attempt_started", "figures"),
        ("worker", "attempt_failed", "figures"),
        ("scheduler", "task_retry_scheduled", "sources"),
        ("scheduler", "task_retry_scheduled", "prices"),
        ("scheduler", "task_retry_scheduled", "figures"),
        ("scheduler", "task_dispatched", "sources"),
        ("scheduler", "task_dispatched", "prices"),
        ("scheduler", "task_dispatched", "figures"),
        ("worker", "attempt_started", "sources"),
        ("worker", "attempt_succeeded", "sources"),
        ("worker", "attempt_started", "prices"),
        ("worker", "attempt_failed", "prices"),
        ("worker", "attempt_started", "figures"),
        ("worker", "attempt_succeeded", "figures"),
        ("judge", "result_accepted", "sources"),
        ("judge", "result_rejected", "figures"),
        ("scheduler", "task_retry_scheduled", "prices"),
        ("scheduler", "task_retry_scheduled", "figures"),
        ("scheduler", "task_dispatched", "prices"),
        ("scheduler", "task_dispatched", "figures"),
        ("worker", "attempt_started", "prices"),
        ("worker", "attempt_failed", "prices"),
        ("worker", "attempt_started", "figures"),
        ("worker", "attempt_succeeded", "figures"),
        ("judge", "result_accepted", "figures"),
        ("scheduler", "task_abandoned", "prices"),
        ("reassign", "task_reassigned", "prices"),
        ("scheduler", "task_dispatched", "quotes"),
        ("worker", "attempt_started", "quotes"),
        ("worker", "attempt_succeeded", "quotes"),
        ("judge", "result_accepted", "quotes"),
        ("scheduler", "task_dispatched", "compare"),
        ("worker", "attempt_started", "compare"),
        ("worker", "attempt_succeeded", "compare"),
        ("judge", "result_accepted", "compare"),
        ("scheduler", "run_finished", None),
        ("synthesizer", "run_synthesized", None),
    ]


def test_ordering_only_reorders_events_within_a_worker_step(
    demo_state: OrchestratorState,
) -> None:
    trace = demo_state["trace"]
    ordered = ordered_trace(demo_state)
    assert sorted(ordered, key=trace.index) == trace
    assert [e.node for e in ordered] == [e.node for e in trace]


def test_each_failure_is_recorded_with_its_cause(demo_state: OrchestratorState) -> None:
    failures = [
        (f.task_id, f.attempt, f.kind, f.error_type, f.message)
        for f in sorted(demo_state["task_failures"], key=lambda f: (f.attempt, f.task_id))
    ]
    invalid = (
        "model output is not a valid WorkerOutput: summary: Field required; "
        "figures: Extra inputs are not permitted"
    )
    timeout = "no response within 0.2s"
    assert failures == [
        ("figures", 1, FailureKind.INVALID_OUTPUT, "InvalidModelOutputError", invalid),
        ("prices", 1, FailureKind.TIMEOUT, "TimeoutError", timeout),
        (
            "sources",
            1,
            FailureKind.EXCEPTION,
            "ConnectionError",
            "search service reset the connection",
        ),
        ("prices", 2, FailureKind.TIMEOUT, "TimeoutError", timeout),
        ("prices", 3, FailureKind.TIMEOUT, "TimeoutError", timeout),
    ]
    failed_events = [e for e in demo_state["trace"] if e.event == "attempt_failed"]
    assert {(e.task_id, e.detail["attempt"], e.detail["message"]) for e in failed_events} == {
        (task_id, attempt, message) for task_id, attempt, _, _, message in failures
    }


def test_final_statuses_results_and_verdicts(demo_state: OrchestratorState) -> None:
    assert demo_state["task_status"] == {
        "sources": TaskStatus.SUCCEEDED,
        "prices": TaskStatus.ABANDONED,
        "quotes": TaskStatus.SUCCEEDED,
        "figures": TaskStatus.SUCCEEDED,
        "compare": TaskStatus.SUCCEEDED,
    }
    assert {task_id: r.attempt for task_id, r in demo_state["results"].items()} == {
        "sources": 2,
        "figures": 3,
        "quotes": 1,
        "compare": 1,
    }
    assert {task_id: (v.attempt, v.decision) for task_id, v in demo_state["verdicts"].items()} == {
        "sources": (2, Verdict.ACCEPT),
        "figures": (3, Verdict.ACCEPT),
        "quotes": (1, Verdict.ACCEPT),
        "compare": (1, Verdict.ACCEPT),
    }
    [rejected] = [e for e in demo_state["trace"] if e.event == "result_rejected"]
    assert rejected.detail == {
        "attempt": 2,
        "decision": "revise",
        "reasons": ["state units for every figure", "cite the page each figure comes from"],
    }
    [revised_start] = [
        e
        for e in demo_state["trace"]
        if e.event == "attempt_started" and e.task_id == "figures" and e.detail["attempt"] == 3
    ]
    assert revised_start.detail["feedback"] == rejected.detail["reasons"]
    assert demo_state["review_failures"] == []


def test_prices_is_reassigned_and_compare_runs_on_the_replacement(
    demo_state: OrchestratorState,
) -> None:
    plan = demo_state["plan"]
    assert plan is not None
    assert [task.id for task in plan.tasks] == ["sources", "prices", "quotes", "figures", "compare"]
    assert plan.tasks[-1].depends_on == ("figures", "quotes")
    [reassigned] = [e for e in demo_state["trace"] if e.event == "task_reassigned"]
    assert reassigned.detail == {
        "abandoned": "prices",
        "replacement": "quotes",
        "reason": "attempt 3 failed (timeout, TimeoutError): no response within 0.2s",
        "origin": "prices",
        "title": "Collect installer quotes",
        "depends_on": [],
        "repointed": ["compare"],
    }
    [compare_start] = [
        e for e in demo_state["trace"] if e.event == "attempt_started" and e.task_id == "compare"
    ]
    assert compare_start.detail["upstream"] == ["quotes", "figures"]


def test_final_report(demo_state: OrchestratorState) -> None:
    report = demo_state["final_report"]
    assert report is not None
    assert report.outcome == "complete"
    assert report.accepted == ("sources", "quotes", "figures", "compare")
    assert [c.task_id for c in report.contributions] == ["sources", "figures", "quotes", "compare"]
    assert report.unresolved == ()
    [reassignment] = report.reassignments
    assert (reassignment.abandoned_id, reassignment.replacement_id) == ("prices", "quotes")
    assert reassignment.reason == (
        "attempt 3 failed (timeout, TimeoutError): no response within 0.2s"
    )


def test_timeline_states_the_key_facts(demo_state: OrchestratorState) -> None:
    timeline = render_timeline(demo_state)

    expected = [
        "sources attempt 1 FAILED (exception)  [running -> failed]",
        "why: ConnectionError: search service reset the connection",
        "detected: the worker caught the exception raised by the model call",
        "prices attempt 1 FAILED (timeout)  [running -> failed]",
        "why: TimeoutError: no response within 0.2s",
        "detected: the per-attempt deadline expired and the worker cancelled the call",
        "figures attempt 1 FAILED (invalid_output)  [running -> failed]",
        "detected: the response did not validate against the WorkerOutput schema",
        "sources: retry as attempt 2  [failed -> retrying]",
        "because: attempt 1 failed (exception, ConnectionError)",
        "sources attempt 2: verdict accept",
        "figures attempt 2: verdict revise",
        "figures: retry as attempt 3  [succeeded -> retrying]",
        "figures attempt 3 started with the judge's feedback",
        "figures attempt 3: verdict accept",
        "prices: ABANDONED, retry budget exhausted after 3 attempt(s)  [failed -> abandoned]",
        "reassign    prices: REASSIGNED to new task quotes  [quotes: pending]",
        "because: attempt 3 failed (timeout, TimeoutError): no response within 0.2s",
        "new task: Collect installer quotes (depends on none)",
        "re-pointed to quotes: compare",
        "dispatch quotes attempt 1  [pending -> running]",
        "quotes attempt 1: verdict accept",
        "dispatch compare attempt 1  [pending -> running]",
        "compare attempt 1: verdict accept",
        "abandoned: prices (reassigned to quotes)",
        "outcome:  complete",
        "accepted: sources, quotes, figures, compare",
        "reassignments:",
        "prices    replaced by quotes",
        "unresolved issues: none",
    ]
    positions = [timeline.find(fact) for fact in expected]
    missing = [fact for fact, position in zip(expected, positions, strict=True) if position < 0]
    assert missing == []
    assert positions == sorted(positions), "facts must appear in timeline order"
    assert "elapsed" not in timeline
    assert "blocked" not in timeline
    assert all(len(line) <= 100 for line in timeline.splitlines())


def test_two_runs_render_the_same_timeline(demo_state: OrchestratorState) -> None:
    assert render_timeline(asyncio.run(run_demo())) == render_timeline(demo_state)


def test_settings_ignore_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORCH_MAX_TASK_RETRIES", "0")
    monkeypatch.setenv("ORCH_WORKER_TIMEOUT_SECONDS", "60")
    monkeypatch.setenv("ORCH_MAX_REASSIGNMENTS", "0")
    settings = demo_settings()
    assert settings.max_task_retries == 2
    assert settings.max_reassignments == 1
    assert settings.worker_timeout_seconds == 0.2


def test_module_runs_as_a_script(demo_state: OrchestratorState) -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "orchestrator.demo"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == ""
    assert completed.stdout.rstrip("\n") == render_timeline(demo_state)
