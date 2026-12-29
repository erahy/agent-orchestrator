"""The deterministic failure demo (``python -m orchestrator.demo``)."""

import asyncio
import subprocess
import sys
from pathlib import Path

import pytest

from orchestrator.demo import demo_settings, main, run_demo
from orchestrator.demo_scenarios import RECOVERY, SCENARIOS, UNRECOVERED, DemoScenario
from orchestrator.schema import FailureKind, IssueKind, RunOutcome, TaskStatus, Verdict
from orchestrator.state import OrchestratorState
from orchestrator.timeline import ordered_trace, render_timeline
from orchestrator.tools import default_tools
from orchestrator.tracing import RunTrace, load_run_trace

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
        ("scheduler", "task_dispatched", "budget"),
        ("worker", "attempt_started", "quotes"),
        ("worker", "attempt_succeeded", "quotes"),
        ("worker", "attempt_started", "budget"),
        ("worker", "tool_failed", "budget"),
        ("worker", "tool_called", "budget"),
        ("worker", "attempt_succeeded", "budget"),
        ("judge", "result_accepted", "quotes"),
        ("judge", "result_accepted", "budget"),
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
        "budget": TaskStatus.SUCCEEDED,
        "compare": TaskStatus.SUCCEEDED,
    }
    assert {task_id: r.attempt for task_id, r in demo_state["results"].items()} == {
        "sources": 2,
        "figures": 3,
        "budget": 1,
        "quotes": 1,
        "compare": 1,
    }
    assert {task_id: (v.attempt, v.decision) for task_id, v in demo_state["verdicts"].items()} == {
        "sources": (2, Verdict.ACCEPT),
        "figures": (3, Verdict.ACCEPT),
        "budget": (1, Verdict.ACCEPT),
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
    assert [task.id for task in plan.tasks] == [
        "sources",
        "prices",
        "quotes",
        "figures",
        "budget",
        "compare",
    ]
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


def test_plan_names_only_registered_tools(demo_state: OrchestratorState) -> None:
    plan = demo_state["plan"]
    assert plan is not None
    tools = default_tools()
    assert {name for task in plan.tasks for name in task.required_tools} == {"calculator"}
    assert all(name in tools for task in plan.tasks for name in task.required_tools)


def test_budget_is_refused_a_tool_then_calls_the_calculator(
    demo_state: OrchestratorState,
) -> None:
    budget = [e for e in demo_state["trace"] if e.task_id == "budget" and e.node == "worker"]
    assert [e.event for e in budget] == [
        "attempt_started",
        "tool_failed",
        "tool_called",
        "attempt_succeeded",
    ]
    started, refused, called, _ = budget
    assert started.detail["tools"] == ["calculator"]
    assert started.detail["usable_tools"] == ["calculator"]
    assert started.detail["upstream"] == ["figures"]
    assert refused.detail == {
        "attempt": 1,
        "call": 1,
        "tool": "search",
        "arguments": {"query": "BEG heat-pump subsidy cap 2026"},
        "reason": "not_allowed",
        "message": "'search' is not allowed for this task; allowed: calculator",
    }
    assert called.detail == {
        "attempt": 1,
        "call": 2,
        "tool": "calculator",
        "arguments": {"expression": "27500 * (100 - 50) / 100"},
        "result": {"value": 13750.0},
    }
    result = demo_state["results"]["budget"]
    assert result.data is not None
    assert result.data["net_price_eur"] == called.detail["result"]["value"]  # type: ignore[index]
    assert not [f for f in demo_state["task_failures"] if f.task_id == "budget"]


def test_final_report(demo_state: OrchestratorState) -> None:
    report = demo_state["final_report"]
    assert report is not None
    assert report.outcome == "complete"
    assert report.accepted == ("sources", "quotes", "figures", "budget", "compare")
    assert [c.task_id for c in report.contributions] == [
        "sources",
        "figures",
        "budget",
        "quotes",
        "compare",
    ]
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
        "dispatch budget attempt 1  [pending -> running]",
        "budget attempt 1 tool call search REFUSED (not_allowed)",
        "why: 'search' is not allowed for this task; allowed: calculator",
        "reported back to the model",
        "budget attempt 1 called calculator",
        'arguments: {"expression": "27500 * (100 - 50) / 100"}',
        'result: {"value": 13750.0}',
        "budget attempt 1 returned a valid result  [running -> succeeded]",
        "quotes attempt 1: verdict accept",
        "budget attempt 1: verdict accept",
        "dispatch compare attempt 1  [pending -> running]",
        "compare attempt 1: verdict accept",
        "abandoned: prices (reassigned to quotes)",
        "outcome:  complete",
        "accepted: sources, quotes, figures, budget, compare",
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


@pytest.fixture(scope="module")
def demo_run_trace(tmp_path_factory: pytest.TempPathFactory) -> RunTrace:
    """The run.json of one ``--trace-out`` demo run, loaded back."""
    path = tmp_path_factory.mktemp("demo") / "run.json"
    assert main(["--trace-out", str(path)]) == 0
    return load_run_trace(path)


def test_main_without_trace_out_prints_the_timeline_and_writes_nothing(
    demo_state: OrchestratorState,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)

    assert main([]) == 0

    assert capsys.readouterr().out == render_timeline(demo_state) + "\n"
    assert list(tmp_path.iterdir()) == []


def test_main_with_trace_out_prints_the_same_timeline_and_names_the_file(
    demo_state: OrchestratorState, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "traces" / "run.json"

    assert main(["--trace-out", str(path)]) == 0

    captured = capsys.readouterr()
    assert captured.out == f"{render_timeline(demo_state)}\n\nRun trace written to {path}\n"
    assert captured.err == ""
    assert load_run_trace(path).schema_version == 4


def test_demo_trace_file_has_the_scripted_events_in_order(demo_run_trace: RunTrace) -> None:
    def events(task_id: str) -> list[tuple[str, object]]:
        return [
            (e.event, e.detail.get("attempt", e.detail.get("next_attempt")))
            for e in demo_run_trace.trace
            if e.task_id == task_id and e.event != "attempt_started"
        ]

    assert events("sources") == [
        ("task_dispatched", 1),
        ("attempt_failed", 1),
        ("task_retry_scheduled", 2),
        ("task_dispatched", 2),
        ("attempt_succeeded", 2),
        ("result_accepted", 2),
    ]
    assert events("prices") == [
        ("task_dispatched", 1),
        ("attempt_failed", 1),
        ("task_retry_scheduled", 2),
        ("task_dispatched", 2),
        ("attempt_failed", 2),
        ("task_retry_scheduled", 3),
        ("task_dispatched", 3),
        ("attempt_failed", 3),
        ("task_abandoned", None),
        ("task_reassigned", None),
    ]
    assert events("figures") == [
        ("task_dispatched", 1),
        ("attempt_failed", 1),
        ("task_retry_scheduled", 2),
        ("task_dispatched", 2),
        ("attempt_succeeded", 2),
        ("result_rejected", 2),
        ("task_retry_scheduled", 3),
        ("task_dispatched", 3),
        ("attempt_succeeded", 3),
        ("result_accepted", 3),
    ]
    assert events("budget") == [
        ("task_dispatched", 1),
        ("tool_failed", 1),
        ("tool_called", 1),
        ("attempt_succeeded", 1),
        ("result_accepted", 1),
    ]
    for task_id in ("quotes", "compare"):
        assert events(task_id) == [
            ("task_dispatched", 1),
            ("attempt_succeeded", 1),
            ("result_accepted", 1),
        ]
    assert [(e.node, e.event) for e in demo_run_trace.trace[:2]] == [
        ("planner", "planning_started"),
        ("planner", "plan_accepted"),
    ]
    assert [(e.node, e.event) for e in demo_run_trace.trace[-2:]] == [
        ("scheduler", "run_finished"),
        ("synthesizer", "run_synthesized"),
    ]
    assert len(demo_run_trace.trace) == 52


def test_demo_trace_file_records_the_failure_the_timeouts_and_the_invalid_output(
    demo_run_trace: RunTrace,
) -> None:
    failures = sorted(
        (f.task_id, f.attempt, f.kind, f.error_type) for f in demo_run_trace.task_failures
    )
    assert failures == [
        ("figures", 1, FailureKind.INVALID_OUTPUT, "InvalidModelOutputError"),
        ("prices", 1, FailureKind.TIMEOUT, "TimeoutError"),
        ("prices", 2, FailureKind.TIMEOUT, "TimeoutError"),
        ("prices", 3, FailureKind.TIMEOUT, "TimeoutError"),
        ("sources", 1, FailureKind.EXCEPTION, "ConnectionError"),
    ]
    failed_events = {
        (e.task_id, e.detail["attempt"], e.detail["kind"], e.detail["message"])
        for e in demo_run_trace.trace
        if e.event == "attempt_failed"
    }
    assert failed_events == {
        (f.task_id, f.attempt, f.kind.value, f.message) for f in demo_run_trace.task_failures
    }
    assert ("prices", 3, "timeout", "no response within 0.2s") in failed_events
    assert ("sources", 1, "exception", "search service reset the connection") in failed_events


def test_demo_trace_file_records_the_reassignment(demo_run_trace: RunTrace) -> None:
    [reassignment] = demo_run_trace.reassignments
    assert (reassignment.abandoned_id, reassignment.origin_id, reassignment.replacement_id) == (
        "prices",
        "prices",
        "quotes",
    )
    assert reassignment.failure is None
    [event] = [e for e in demo_run_trace.trace if e.event == "task_reassigned"]
    assert (event.node, event.task_id) == ("reassign", "prices")
    assert event.detail["replacement"] == "quotes"
    assert event.detail["repointed"] == ["compare"]
    assert demo_run_trace.plan is not None
    assert [t.id for t in demo_run_trace.plan.tasks] == [
        "sources",
        "prices",
        "quotes",
        "figures",
        "budget",
        "compare",
    ]
    assert demo_run_trace.plan.tasks[-1].depends_on == ("figures", "quotes")
    assert demo_run_trace.task_status == {
        "sources": TaskStatus.SUCCEEDED,
        "prices": TaskStatus.ABANDONED,
        "quotes": TaskStatus.SUCCEEDED,
        "figures": TaskStatus.SUCCEEDED,
        "budget": TaskStatus.SUCCEEDED,
        "compare": TaskStatus.SUCCEEDED,
    }


def test_demo_trace_file_records_the_verdicts(demo_run_trace: RunTrace) -> None:
    latest = {task_id: (v.attempt, v.decision) for task_id, v in demo_run_trace.verdicts.items()}
    assert latest == {
        "sources": (2, Verdict.ACCEPT),
        "figures": (3, Verdict.ACCEPT),
        "budget": (1, Verdict.ACCEPT),
        "quotes": (1, Verdict.ACCEPT),
        "compare": (1, Verdict.ACCEPT),
    }
    assert "prices" not in demo_run_trace.results
    [rejected] = [e for e in demo_run_trace.trace if e.event == "result_rejected"]
    assert (rejected.node, rejected.task_id) == ("judge", "figures")
    assert rejected.detail == {
        "attempt": 2,
        "decision": "revise",
        "reasons": ["state units for every figure", "cite the page each figure comes from"],
    }
    assert demo_run_trace.review_failures == ()


def test_demo_trace_file_records_the_final_report(demo_run_trace: RunTrace) -> None:
    report = demo_run_trace.final_report
    assert report is not None
    assert report.outcome is RunOutcome.COMPLETE
    assert report.accepted == ("sources", "quotes", "figures", "budget", "compare")
    assert report.unresolved == ()
    assert report.reassignments == demo_run_trace.reassignments
    assert report.summary is not None
    assert report.summary.startswith("Two 2026 reports put the average installed")
    assert demo_run_trace.trace[-1].detail["outcome"] == "complete"
    assert {task_id: r.attempt for task_id, r in demo_run_trace.results.items()} == {
        "sources": 2,
        "figures": 3,
        "budget": 1,
        "quotes": 1,
        "compare": 1,
    }


def test_module_writes_the_trace_file_as_a_script(tmp_path: Path) -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "orchestrator.demo", "--trace-out", "run.json"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == ""
    assert completed.stdout.endswith("Run trace written to run.json\n")
    loaded = load_run_trace(tmp_path / "run.json")
    assert loaded.final_report is not None
    assert loaded.final_report.outcome is RunOutcome.COMPLETE
    assert str(tmp_path) not in (tmp_path / "run.json").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def unrecovered_state() -> OrchestratorState:
    return asyncio.run(run_demo(UNRECOVERED))


def test_unrecovered_run_ends_with_an_abandoned_replacement_and_a_blocked_task(
    unrecovered_state: OrchestratorState,
) -> None:
    assert unrecovered_state["task_status"] == {
        "figures": TaskStatus.SUCCEEDED,
        "prices": TaskStatus.ABANDONED,
        "quotes": TaskStatus.ABANDONED,
        "compare": TaskStatus.PENDING,
    }
    assert sorted((f.task_id, f.attempt, f.kind) for f in unrecovered_state["task_failures"]) == [
        ("prices", 1, FailureKind.TIMEOUT),
        ("prices", 2, FailureKind.TIMEOUT),
        ("prices", 3, FailureKind.TIMEOUT),
        ("quotes", 1, FailureKind.EXCEPTION),
    ]
    rejected = [
        (e.task_id, e.detail["attempt"])
        for e in unrecovered_state["trace"]
        if e.event == "result_rejected"
    ]
    assert rejected == [("quotes", 2), ("quotes", 3)]
    assert not [e for e in unrecovered_state["trace"] if e.task_id == "compare"]


def test_unrecovered_replacement_is_corrected_once_and_not_replaced_again(
    unrecovered_state: OrchestratorState,
) -> None:
    events = [
        (e.node, e.event, e.task_id)
        for e in unrecovered_state["trace"]
        if "reassign" in e.event or e.node == "reassign"
    ]
    assert events == [
        ("reassign", "reassignment_attempt_failed", "prices"),
        ("reassign", "task_reassigned", "prices"),
        ("scheduler", "reassignment_failed", "quotes"),
    ]
    [refused] = [e for e in unrecovered_state["trace"] if e.event == "reassignment_attempt_failed"]
    assert "unknown tool 'web_search'" in str(refused.detail["failure"])
    replaced, spent = unrecovered_state["reassignments"]
    assert (replaced.abandoned_id, replaced.replacement_id) == ("prices", "quotes")
    assert (spent.abandoned_id, spent.origin_id, spent.replacement_id) == ("quotes", "prices", None)
    assert spent.failure is not None
    assert "budget spent" in spent.failure


def test_unrecovered_report_is_partial_and_lists_what_is_missing(
    unrecovered_state: OrchestratorState,
) -> None:
    report = unrecovered_state["final_report"]
    assert report is not None
    assert report.outcome is RunOutcome.PARTIAL
    assert report.accepted == ("figures",)
    assert [(issue.kind, issue.task_id) for issue in report.unresolved] == [
        (IssueKind.ABANDONED, "quotes"),
        (IssueKind.BLOCKED, "compare"),
        (IssueKind.MODEL_NOTED, None),
    ]


@pytest.mark.parametrize("scenario", SCENARIOS.values(), ids=lambda s: s.name)
def test_readme_shows_the_real_output(scenario: DemoScenario) -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    first = {
        RECOVERY.name: "Timeline\n",
        UNRECOVERED.name: "  scheduler   prices: ABANDONED",
    }[scenario.name]
    timeline = render_timeline(asyncio.run(run_demo(scenario)))
    assert f"```text\n{timeline[timeline.index(first) :]}\n```" in readme


def test_main_runs_the_chosen_scenario(
    unrecovered_state: OrchestratorState, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--scenario", "unrecovered"]) == 0
    assert capsys.readouterr().out == render_timeline(unrecovered_state) + "\n"


def test_main_refuses_an_unknown_scenario(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["--scenario", "nope"])
    assert stopped.value.code == 2
    assert "invalid choice: 'nope'" in capsys.readouterr().err
