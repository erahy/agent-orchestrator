"""Reducers in isolation, and inside a real LangGraph fan-out where workers write concurrently."""

import asyncio
from typing import Any, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from orchestrator.graph import OrchestratorGraph
from orchestrator.schema import (
    FailureKind,
    JudgeVerdict,
    TaskFailure,
    TaskStatus,
    TraceEvent,
    Verdict,
    WorkerResult,
)
from orchestrator.state import (
    ConflictingResultError,
    OrchestratorState,
    merge_results,
    merge_statuses,
    merge_verdicts,
)


def result(task_id: str, attempt: int = 1, summary: str = "done") -> WorkerResult:
    return WorkerResult(task_id=task_id, attempt=attempt, summary=summary)


class TestMergeResults:
    def test_disjoint_keys_are_combined(self) -> None:
        merged = merge_results({"a": result("a")}, {"b": result("b")})
        assert set(merged) == {"a", "b"}

    def test_does_not_mutate_inputs(self) -> None:
        left = {"a": result("a")}
        merge_results(left, {"b": result("b")})
        assert set(left) == {"a"}

    def test_higher_attempt_wins_in_either_order(self) -> None:
        first, second = result("a", 1, "first"), result("a", 2, "second")
        assert merge_results({"a": first}, {"a": second})["a"] == second
        assert merge_results({"a": second}, {"a": first})["a"] == second

    def test_identical_redelivery_is_idempotent(self) -> None:
        assert merge_results({"a": result("a")}, {"a": result("a")}) == {"a": result("a")}

    def test_conflicting_results_for_same_attempt_raise(self) -> None:
        with pytest.raises(ConflictingResultError, match="task 'a' attempt 1"):
            merge_results({"a": result("a", 1, "one")}, {"a": result("a", 1, "other")})

    def test_key_must_match_task_id(self) -> None:
        with pytest.raises(ValueError, match="written under key 'b'"):
            merge_results({}, {"b": result("a")})


def test_merge_statuses_overlays_right_onto_left() -> None:
    merged = merge_statuses(
        {"a": TaskStatus.RUNNING, "b": TaskStatus.RUNNING}, {"a": TaskStatus.SUCCEEDED}
    )
    assert merged == {"a": TaskStatus.SUCCEEDED, "b": TaskStatus.RUNNING}


class WorkerInput(TypedDict):
    task_id: str
    fail: bool


def worker(state: WorkerInput) -> dict[str, Any]:
    task_id = state["task_id"]
    trace = [TraceEvent(node="worker", event="finished", task_id=task_id)]
    if state["fail"]:
        failure = TaskFailure(
            task_id=task_id,
            attempt=1,
            kind=FailureKind.EXCEPTION,
            error_type="RuntimeError",
            message="boom",
        )
        return {
            "task_status": {task_id: TaskStatus.FAILED},
            "task_failures": [failure],
            "trace": trace,
        }
    return {
        "task_status": {task_id: TaskStatus.SUCCEEDED},
        "results": {task_id: result(task_id)},
        "trace": trace,
    }


def build_fan_out_graph(payloads: list[WorkerInput]) -> OrchestratorGraph:
    builder = StateGraph(OrchestratorState)
    builder.add_node("worker", worker, input_schema=WorkerInput)
    builder.add_conditional_edges(START, lambda _state: [Send("worker", p) for p in payloads])
    builder.add_edge("worker", END)
    return builder.compile()


def test_parallel_workers_do_not_clobber_each_other() -> None:
    payloads: list[WorkerInput] = [
        {"task_id": "a", "fail": False},
        {"task_id": "b", "fail": True},
        {"task_id": "c", "fail": False},
        {"task_id": "d", "fail": True},
    ]
    initial: OrchestratorState = {
        "objective": "fan out",
        "task_status": {"a": TaskStatus.RUNNING, "b": TaskStatus.RUNNING},
        "trace": [TraceEvent(node="test", event="seed")],
    }
    final = asyncio.run(build_fan_out_graph(payloads).ainvoke(initial))

    assert final["task_status"] == {
        "a": TaskStatus.SUCCEEDED,
        "b": TaskStatus.FAILED,
        "c": TaskStatus.SUCCEEDED,
        "d": TaskStatus.FAILED,
    }
    assert set(final["results"]) == {"a", "c"}
    assert sorted(f.task_id for f in final["task_failures"]) == ["b", "d"]
    assert final["trace"][0].event == "seed"
    assert sorted(e.task_id or "" for e in final["trace"][1:]) == ["a", "b", "c", "d"]


def test_duplicate_dispatch_of_same_attempt_is_detected() -> None:
    def conflicting_worker(state: WorkerInput) -> dict[str, Any]:
        summary = "left" if state["fail"] else "right"
        return {"results": {state["task_id"]: result(state["task_id"], 1, summary)}}

    builder = StateGraph(OrchestratorState)
    builder.add_node("worker", conflicting_worker, input_schema=WorkerInput)
    builder.add_conditional_edges(
        START,
        lambda _state: [
            Send("worker", {"task_id": "a", "fail": True}),
            Send("worker", {"task_id": "a", "fail": False}),
        ],
    )
    builder.add_edge("worker", END)
    with pytest.raises(ConflictingResultError):
        asyncio.run(builder.compile().ainvoke({"objective": "conflict"}))


def test_merge_verdicts_keeps_the_latest_attempt_and_rejects_conflicts() -> None:
    accept_1 = JudgeVerdict(task_id="a", attempt=1, decision=Verdict.ACCEPT)
    revise_2 = JudgeVerdict(task_id="a", attempt=2, decision=Verdict.REVISE, reasons=("x",))
    assert merge_verdicts({"a": revise_2}, {"a": accept_1}) == {"a": revise_2}
    assert merge_verdicts({"a": accept_1}, {"a": revise_2}) == {"a": revise_2}
    assert merge_verdicts({"a": accept_1}, {"a": accept_1}) == {"a": accept_1}
    retry_1 = JudgeVerdict(task_id="a", attempt=1, decision=Verdict.RETRY, reasons=("y",))
    with pytest.raises(ConflictingResultError, match="two different verdicts"):
        merge_verdicts({"a": accept_1}, {"a": retry_1})
    with pytest.raises(ValueError, match="written under key 'b'"):
        merge_verdicts({}, {"b": accept_1})
