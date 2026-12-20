"""Run trace export (``orchestrator.tracing.export``): build, write, load, and its errors."""

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from orchestrator.demo import run_demo
from orchestrator.schema import (
    FailureKind,
    FinalReport,
    IssueKind,
    PlannerFailure,
    PlannerFailureKind,
    ReviewFailure,
    RunOutcome,
    StopReason,
    TaskStatus,
    TraceEvent,
    UnresolvedIssue,
    WorkerResult,
)
from orchestrator.state import OrchestratorState
from orchestrator.tracing import (
    SCHEMA_VERSION,
    MalformedRunTraceError,
    RunTrace,
    RunTraceError,
    UnsupportedRunTraceVersionError,
    build_run_trace,
    dump_run_trace,
    load_run_trace,
    write_run_trace,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STATE_KEYS = set(OrchestratorState.__annotations__)


@pytest.fixture(scope="module")
def demo_state() -> OrchestratorState:
    return asyncio.run(run_demo())


def failed_planning_state() -> OrchestratorState:
    """A run that never got a plan: only the planner and the synthesizer wrote anything."""
    objective = "Résumé des prix : pompes à chaleur"
    failure = PlannerFailure(
        attempt=1,
        kind=PlannerFailureKind.INVALID_PLAN,
        error_type="PlanValidationError",
        message="plan has 1 issue",
        details=("task 'a' depends on itself",),
    )
    return {
        "objective": objective,
        "plan": None,
        "planner_failures": [failure],
        "trace": [TraceEvent(node="planner", event="planning_failed", detail={"attempts": 1})],
        "final_report": FinalReport(
            objective=objective,
            outcome=RunOutcome.FAILED,
            unresolved=(UnresolvedIssue(kind=IssueKind.PLANNING_FAILED, detail="no valid plan"),),
        ),
    }


def written(state: OrchestratorState, path: Path) -> dict[str, Any]:
    write_run_trace(state, path)
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return document


def test_model_has_one_field_per_state_key_plus_the_version_and_stop_reason() -> None:
    assert set(RunTrace.model_fields) == STATE_KEYS | {"schema_version", "stopped"}


def test_build_copies_every_state_key(demo_state: OrchestratorState) -> None:
    run_trace = build_run_trace(demo_state)

    assert run_trace.schema_version == SCHEMA_VERSION == 4
    assert run_trace.run_id is None, "the demo invokes the graph directly, without a run id"
    assert run_trace.objective == demo_state["objective"]
    assert run_trace.plan == demo_state["plan"]
    assert run_trace.task_status == demo_state["task_status"]
    assert run_trace.results == demo_state["results"]
    assert list(run_trace.task_failures) == demo_state["task_failures"]
    assert list(run_trace.planner_failures) == demo_state["planner_failures"] == []
    assert run_trace.verdicts == demo_state["verdicts"]
    assert list(run_trace.review_failures) == demo_state["review_failures"] == []
    assert list(run_trace.reassignments) == demo_state["reassignments"]
    assert list(run_trace.trace) == demo_state["trace"]
    assert run_trace.final_report == demo_state["final_report"]
    assert run_trace.stopped is None


@pytest.mark.parametrize("reason", StopReason)
def test_stop_reason_is_exported(tmp_path: Path, reason: StopReason) -> None:
    path = tmp_path / "run.json"
    returned = write_run_trace({"objective": "Cut short"}, path, stopped=reason)
    assert load_run_trace(path) == returned
    assert json.loads(path.read_text(encoding="utf-8"))["stopped"] == reason.value


def test_round_trip_of_the_demo_run(demo_state: OrchestratorState, tmp_path: Path) -> None:
    path = tmp_path / "run.json"

    returned = write_run_trace(demo_state, path)

    loaded = load_run_trace(path)
    assert loaded == build_run_trace(demo_state)
    assert returned == loaded
    # Timestamps survive as the same instants, still timezone-aware.
    assert [e.timestamp for e in loaded.trace] == [e.timestamp for e in demo_state["trace"]]
    assert all(e.timestamp.utcoffset() is not None for e in loaded.trace)


def test_run_id_is_exported(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    write_run_trace({"objective": "Named", "run_id": "0123456789ab"}, path)
    assert load_run_trace(path).run_id == "0123456789ab"


def test_round_trip_of_a_run_without_a_plan(tmp_path: Path) -> None:
    state = failed_planning_state()
    path = tmp_path / "run.json"

    write_run_trace(state, path)

    loaded = load_run_trace(path)
    assert loaded == build_run_trace(state)
    assert loaded.plan is None
    assert loaded.planner_failures[0].details == ("task 'a' depends on itself",)
    assert loaded.task_status == {}
    assert loaded.results == {}


def test_round_trip_of_a_state_with_only_an_objective(tmp_path: Path) -> None:
    state: OrchestratorState = {"objective": "Nothing ran"}
    path = tmp_path / "run.json"

    assert written(state, path) == {
        "schema_version": 4,
        "run_id": None,
        "objective": "Nothing ran",
        "plan": None,
        "task_status": {},
        "results": {},
        "task_failures": [],
        "planner_failures": [],
        "verdicts": {},
        "review_failures": [],
        "reassignments": [],
        "trace": [],
        "final_report": None,
        "stopped": None,
    }
    assert load_run_trace(path) == build_run_trace(state)


def test_round_trip_keeps_review_failures_and_nested_result_data(tmp_path: Path) -> None:
    stamp = datetime(2026, 1, 2, 3, 4, 5, 678901, tzinfo=UTC)
    state: OrchestratorState = {
        "objective": "Review fails",
        "task_status": {"a": TaskStatus.SUCCEEDED},
        "results": {
            "a": WorkerResult(
                task_id="a",
                attempt=2,
                summary="done",
                data={"ratio": 5.5, "nested": {"items": [1, "two", None, True]}},
            )
        },
        "review_failures": [
            ReviewFailure(
                task_id="a",
                attempt=2,
                kind=FailureKind.TIMEOUT,
                error_type="TimeoutError",
                message="no verdict within 1s",
                timestamp=stamp,
            )
        ],
    }
    path = tmp_path / "run.json"

    document = written(state, path)

    assert document["review_failures"][0]["timestamp"] == "2026-01-02T03:04:05.678901Z"
    assert document["task_status"] == {"a": "succeeded"}
    loaded = load_run_trace(path)
    assert loaded == build_run_trace(state)
    assert loaded.review_failures[0].timestamp == stamp
    assert loaded.results["a"].data == {"ratio": 5.5, "nested": {"items": [1, "two", None, True]}}


def test_file_is_utf8_with_sorted_keys_lf_endings_and_a_final_newline(tmp_path: Path) -> None:
    state = failed_planning_state()
    path = tmp_path / "run.json"

    run_trace = write_run_trace(state, path)

    raw = path.read_bytes()
    text = raw.decode("utf-8")
    assert b"\r" not in raw
    assert text.endswith("}\n")
    assert "Résumé des prix : pompes à chaleur" in text, "non-ASCII text is written as is"
    assert text == dump_run_trace(run_trace)

    def assert_sorted(value: object) -> None:
        if isinstance(value, dict):
            assert list(value) == sorted(value)
            for item in value.values():
                assert_sorted(item)
        elif isinstance(value, list):
            for item in value:
                assert_sorted(item)

    assert_sorted(json.loads(text))


def test_key_order_does_not_depend_on_the_order_the_state_was_filled(tmp_path: Path) -> None:
    def result(task_id: str) -> WorkerResult:
        return WorkerResult(task_id=task_id, attempt=1, summary=f"{task_id} done")

    stamp = datetime(2026, 1, 1, tzinfo=UTC)
    event = TraceEvent(node="scheduler", event="run_finished", timestamp=stamp)
    one: OrchestratorState = {
        "objective": "Same run",
        "task_status": {"a": TaskStatus.SUCCEEDED, "b": TaskStatus.SUCCEEDED},
        "results": {"a": result("a"), "b": result("b")},
        "trace": [event],
    }
    other: OrchestratorState = {
        "trace": [event],
        "results": {"b": result("b"), "a": result("a")},
        "task_status": {"b": TaskStatus.SUCCEEDED, "a": TaskStatus.SUCCEEDED},
        "objective": "Same run",
    }

    write_run_trace(one, tmp_path / "one.json")
    write_run_trace(other, tmp_path / "other.json")

    assert (tmp_path / "one.json").read_bytes() == (tmp_path / "other.json").read_bytes()


def test_file_holds_no_paths_or_environment_data(
    demo_state: OrchestratorState, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORCH_MODEL_API_KEY", "sentinel-key-value")
    path = tmp_path / "nested" / "dir" / "run.json"

    write_run_trace(demo_state, path)

    text = path.read_text(encoding="utf-8")
    assert "sentinel-key-value" not in text
    for fragment in (str(tmp_path), tmp_path.as_posix(), str(REPO_ROOT), REPO_ROOT.as_posix()):
        assert fragment not in text
        assert json.dumps(fragment)[1:-1] not in text
    assert str(Path.home()) not in text
    assert json.dumps(str(Path.home()))[1:-1] not in text


def test_write_creates_parent_directories_and_overwrites(tmp_path: Path) -> None:
    path = tmp_path / "out" / "runs" / "run.json"
    write_run_trace({"objective": "First"}, path)

    write_run_trace({"objective": "Second"}, path)

    assert load_run_trace(path).objective == "Second"


@pytest.mark.parametrize("version", [0, 1, 2, 3, 99, "4", 4.0, True, None])
def test_other_schema_versions_are_refused(
    demo_state: OrchestratorState, tmp_path: Path, version: object
) -> None:
    path = tmp_path / "run.json"
    document = written(demo_state, path)
    document["schema_version"] = version
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(UnsupportedRunTraceVersionError) as raised:
        load_run_trace(path)

    assert raised.value.found == version
    assert type(raised.value.found) is type(version)
    assert str(raised.value) == (
        f"run.json: unsupported run trace schema_version {version!r} (this version reads 4)"
    )
    assert isinstance(raised.value, RunTraceError)


def test_missing_schema_version_is_refused(demo_state: OrchestratorState, tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    document = written(demo_state, path)
    del document["schema_version"]
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(UnsupportedRunTraceVersionError, match="schema_version None"):
        load_run_trace(path)


def test_version_is_checked_before_the_rest_of_the_document(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    path.write_text('{"schema_version": 5, "layout": "something newer"}', encoding="utf-8")

    with pytest.raises(UnsupportedRunTraceVersionError):
        load_run_trace(path)


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (b"", "not UTF-8 JSON"),
        (b"{not json", "not UTF-8 JSON"),
        (b'{"schema_version": 4, "objective": "cut off', "not UTF-8 JSON"),
        (b"\xff\xfe\x00{", "not UTF-8 JSON"),
        (b"[]", "expected a JSON object, got list"),
        (b'"run"', "expected a JSON object, got str"),
        (b"null", "expected a JSON object, got NoneType"),
    ],
)
def test_files_that_are_not_a_json_object_are_malformed(
    tmp_path: Path, content: bytes, expected: str
) -> None:
    path = tmp_path / "run.json"
    path.write_bytes(content)

    with pytest.raises(MalformedRunTraceError) as raised:
        load_run_trace(path)

    assert str(raised.value).startswith("run.json: ")
    assert expected in str(raised.value)
    assert isinstance(raised.value, RunTraceError)


def test_schema_violations_are_malformed_and_name_the_field(
    demo_state: OrchestratorState, tmp_path: Path
) -> None:
    path = tmp_path / "run.json"
    document = written(demo_state, path)
    document["task_status"]["sources"] = "exploded"
    document["trace"][0]["node"] = ""
    document["hostname"] = "build-01"
    del document["objective"]
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(MalformedRunTraceError) as raised:
        load_run_trace(path)

    message = str(raised.value)
    assert message.startswith("run.json: not a valid run trace: ")
    assert "objective: Field required" in message
    assert "task_status.sources: " in message
    assert "trace.0.node: " in message
    assert "hostname: Extra inputs are not permitted" in message


def test_a_result_filed_under_another_task_is_still_loaded_as_written(tmp_path: Path) -> None:
    """The file is validated field by field, not re-checked against the state reducers."""
    path = tmp_path / "run.json"
    document = written({"objective": "Edited by hand"}, path)
    document["results"] = {"b": {"task_id": "a", "attempt": 1, "summary": "s", "data": {}}}
    path.write_text(json.dumps(document), encoding="utf-8")

    assert load_run_trace(path).results["b"].task_id == "a"


def test_missing_file_raises_the_os_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_run_trace(tmp_path / "absent.json")


def test_run_trace_is_frozen_and_rejects_unknown_fields() -> None:
    run_trace = RunTrace(objective="Frozen")
    with pytest.raises(ValueError, match="frozen"):
        run_trace.objective = "Changed"  # type: ignore[misc]
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        RunTrace.model_validate({"objective": "Extra", "cwd": "somewhere"})
