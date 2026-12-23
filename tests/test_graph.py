"""End-to-end runs of the compiled graph: planner, scheduler and parallel workers.

The planner and workers are driven by ScriptedModel (deterministic replay, not an LLM). Worker
scripts are keyed by task id, so each worker replays its own script whatever order the event
loop runs them in.
"""

import asyncio
import time
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel

from orchestrator.config import OrchestratorSettings
from orchestrator.graph import build_graph, run_config
from orchestrator.providers import (
    Delayed,
    Message,
    ScriptedModel,
    ScriptedResponse,
    StructuredModel,
)
from orchestrator.schema import FailureKind, TaskStatus, TraceEvent
from orchestrator.workers import task_script_key
from tests.factories import AcceptingJudge, ListingSynthesizer

S = TaskStatus


def task(task_id: str, *depends_on: str) -> dict[str, Any]:
    return {
        "id": task_id,
        "title": f"Task {task_id}",
        "instructions": f"Do {task_id}.",
        "depends_on": list(depends_on),
    }


DIAMOND = {
    "objective": "diamond",
    "tasks": [task("a"), task("b", "a"), task("c", "a"), task("d", "b", "c")],
}


def ok(task_id: str) -> dict[str, Any]:
    return {"summary": f"{task_id} done", "data": {"task": task_id}}


def run(
    plan: Mapping[str, Any],
    worker_model: StructuredModel,
    *,
    timeout: float = 1.0,
    retries: int = 0,
    judge_model: StructuredModel | None = None,
) -> dict[str, Any]:
    # Reassignment is off here so abandoned tasks stay final; tests/test_reassignment.py covers it.
    settings = OrchestratorSettings(
        _env_file=None,
        worker_timeout_seconds=timeout,
        max_task_retries=retries,
        max_reassignments=0,
    )
    graph = build_graph(
        ScriptedModel([dict(plan)]),
        settings,
        worker_model=worker_model,
        judge_model=AcceptingJudge() if judge_model is None else judge_model,
        synthesizer_model=ListingSynthesizer(),
    )
    return asyncio.run(graph.ainvoke({"objective": plan["objective"]}, config=run_config(settings)))


def keyed(scripts: Mapping[str, Sequence[ScriptedResponse]]) -> ScriptedModel:
    return ScriptedModel.keyed(scripts, key=task_script_key, name="workers")


def dispatch_layers(trace: list[TraceEvent]) -> list[list[str]]:
    """Task ids grouped by scheduler pass (runs of consecutive dispatch events)."""
    layers: list[list[str]] = []
    previous = ""
    for event in trace:
        if event.event == "task_dispatched":
            if previous != "task_dispatched":
                layers.append([])
            layers[-1].append(event.task_id or "")
        previous = event.event
    return layers


def run_finished(trace: list[TraceEvent]) -> TraceEvent:
    [event] = [e for e in trace if e.event == "run_finished"]
    return event


def test_diamond_runs_in_dependency_layers() -> None:
    workers = keyed({task_id: [ok(task_id)] for task_id in "abcd"})
    final = run(DIAMOND, workers)

    assert final["task_status"] == dict.fromkeys("abcd", S.SUCCEEDED)
    assert dispatch_layers(final["trace"]) == [["a"], ["b", "c"], ["d"]]
    assert {task_id: r.attempt for task_id, r in final["results"].items()} == dict.fromkeys(
        "abcd", 1
    )
    assert final["results"]["d"].data == {"task": "d"}
    assert final["task_failures"] == []
    assert run_finished(final["trace"]).detail == {
        "succeeded": ["a", "b", "c", "d"],
        "unreviewed": [],
        "abandoned": [],
        "blocked": {},
    }
    assert workers.remaining == 0


def test_workers_see_only_their_direct_upstream_results() -> None:
    workers = keyed({task_id: [ok(task_id)] for task_id in "abcd"})
    run(DIAMOND, workers)

    [d_call] = workers.calls_for("d")
    d_prompt = d_call.messages[-1].content
    assert "b done" in d_prompt
    assert "c done" in d_prompt
    assert "a done" not in d_prompt
    [a_call] = workers.calls_for("a")
    assert a_call.messages[-1].content.endswith("Upstream results:\nnone")


def test_timed_out_worker_leaves_dependents_unrun_and_run_terminates() -> None:
    workers = keyed(
        {
            "a": [ok("a")],
            "b": [Delayed(10.0, ok("b"))],
            "c": [ok("c")],
            "d": [ok("d")],
        }
    )
    started = time.perf_counter()
    final = run(DIAMOND, workers, timeout=0.1)
    elapsed = time.perf_counter() - started

    assert elapsed < 2.0, "the slow call must be cancelled at the timeout"
    assert final["task_status"] == {
        "a": S.SUCCEEDED,
        "b": S.ABANDONED,
        "c": S.SUCCEEDED,
        "d": S.PENDING,
    }
    [failure] = final["task_failures"]
    assert (failure.task_id, failure.attempt, failure.kind) == ("b", 1, FailureKind.TIMEOUT)
    assert set(final["results"]) == {"a", "c"}
    assert workers.calls_for("d") == []
    assert run_finished(final["trace"]).detail["blocked"] == {"d": ["b"]}
    assert "d" not in [e.task_id for e in final["trace"] if e.event == "task_dispatched"]


def test_exception_and_invalid_output_are_recorded_and_independent_tasks_still_run() -> None:
    plan = {
        "objective": "mixed",
        "tasks": [task("boom"), task("bad"), task("fine"), task("after_fine", "fine")],
    }
    workers = keyed(
        {
            "boom": [RuntimeError("tool crashed")],
            "bad": [{"summary": ""}],
            "fine": [ok("fine")],
            "after_fine": [ok("after_fine")],
        }
    )
    final = run(plan, workers)

    assert final["task_status"] == {
        "boom": S.ABANDONED,
        "bad": S.ABANDONED,
        "fine": S.SUCCEEDED,
        "after_fine": S.SUCCEEDED,
    }
    kinds = {f.task_id: f.kind for f in final["task_failures"]}
    assert kinds == {"boom": FailureKind.EXCEPTION, "bad": FailureKind.INVALID_OUTPUT}
    assert run_finished(final["trace"]).detail["blocked"] == {}


def test_failed_tasks_are_not_dispatched_again() -> None:
    workers = keyed({"a": [RuntimeError("down")], "b": [ok("b")]})
    final = run({"objective": "x", "tasks": [task("a"), task("b", "a")]}, workers)

    dispatched = [e.task_id for e in final["trace"] if e.event == "task_dispatched"]
    assert dispatched == ["a"]
    assert len(workers.calls_for("a")) == 1
    assert final["task_status"] == {"a": S.ABANDONED, "b": S.PENDING}


class BarrierModel:
    """Test double, not an LLM: each call waits until ``parties`` calls are in flight at once.

    Run sequentially, the first call would wait forever and hit the worker timeout, so every
    task succeeding proves the workers really ran concurrently.
    """

    def __init__(self, parties: int) -> None:
        self.parties = parties
        self.in_flight = 0
        self.max_in_flight = 0
        self._all_arrived = asyncio.Event()

    @property
    def name(self) -> str:
        return "barrier"

    async def generate[T: BaseModel](self, messages: Sequence[Message], schema: type[T]) -> T:
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        if self.in_flight >= self.parties:
            self._all_arrived.set()
        try:
            await self._all_arrived.wait()
        finally:
            self.in_flight -= 1
        return schema.model_validate({"summary": task_script_key(messages, schema.__name__)})


def test_independent_tasks_run_concurrently() -> None:
    model = BarrierModel(parties=3)
    plan = {"objective": "fan out", "tasks": [task("x"), task("y"), task("z")]}
    final = run(plan, model, timeout=2.0)

    assert final["task_status"] == dict.fromkeys("xyz", S.SUCCEEDED)
    assert model.max_in_flight == 3


def test_parallel_slow_tasks_finish_in_about_one_timeout() -> None:
    # Each task takes 0.4 s against a 0.6 s budget; run one after another they would need 0.8 s.
    workers = keyed({task_id: [Delayed(0.4, ok(task_id))] for task_id in ("p", "q")})
    plan = {"objective": "two slow", "tasks": [task("p"), task("q")]}

    started = time.perf_counter()
    final = run(plan, workers, timeout=0.6)
    elapsed = time.perf_counter() - started

    assert final["task_status"] == dict.fromkeys(("p", "q"), S.SUCCEEDED)
    assert elapsed < 0.75


def judge(scripts: Mapping[str, Sequence[ScriptedResponse]]) -> ScriptedModel:
    return ScriptedModel.keyed(scripts, key=task_script_key, name="judge")


ACCEPT = {"decision": "accept"}
CHAIN = {"objective": "chain", "tasks": [task("a"), task("b", "a")]}


def events(trace: list[TraceEvent], task_id: str) -> list[str]:
    return [e.event for e in trace if e.task_id == task_id]


def test_failed_attempt_is_retried_and_the_run_recovers() -> None:
    workers = keyed({"a": [RuntimeError("flaky tool"), ok("a")], "b": [ok("b")]})
    judges = judge({"a": [ACCEPT], "b": [ACCEPT]})
    final = run(CHAIN, workers, retries=1, judge_model=judges)

    assert final["task_status"] == {"a": S.SUCCEEDED, "b": S.SUCCEEDED}
    assert final["results"]["a"].attempt == 2
    [failure] = final["task_failures"]
    assert (failure.task_id, failure.attempt, failure.kind) == ("a", 1, FailureKind.EXCEPTION)
    assert events(final["trace"], "a") == [
        "task_dispatched",
        "attempt_started",
        "attempt_failed",
        "task_retry_scheduled",
        "task_dispatched",
        "attempt_started",
        "attempt_succeeded",
        "result_accepted",
    ]
    assert final["verdicts"]["a"].attempt == 2
    assert workers.remaining == 0
    assert judges.remaining == 0


def test_revise_verdict_reruns_the_task_with_feedback_before_dependents_start() -> None:
    workers = keyed({"a": [ok("a"), {"summary": "a with sources"}], "b": [ok("b")]})
    judges = judge(
        {
            "a": [{"decision": "revise", "reasons": ["cite your sources"]}, ACCEPT],
            "b": [ACCEPT],
        }
    )
    final = run(CHAIN, workers, retries=2, judge_model=judges)

    assert final["task_status"] == {"a": S.SUCCEEDED, "b": S.SUCCEEDED}
    assert final["results"]["a"].summary == "a with sources"
    first, second = workers.calls_for("a")
    assert "Reviewer feedback" not in first.messages[-1].content
    assert second.messages[-1].content.endswith(
        "Reviewer feedback on the previous attempt:\n- cite your sources"
    )
    [b_call] = workers.calls_for("b")
    assert "a with sources" in b_call.messages[-1].content, "b must see only the revised result"
    assert final["task_failures"] == []


def test_exhausted_retry_budget_abandons_the_task_and_blocks_dependents() -> None:
    workers = keyed({"a": [Delayed(5.0, ok("a")), {"summary": ""}, ok("a")], "b": [ok("b")]})
    judges = judge({"a": [{"decision": "retry", "reasons": ["output is truncated"]}]})
    final = run(CHAIN, workers, timeout=0.1, retries=2, judge_model=judges)

    assert final["task_status"] == {"a": S.ABANDONED, "b": S.PENDING}
    assert [(f.attempt, f.kind) for f in final["task_failures"]] == [
        (1, FailureKind.TIMEOUT),
        (2, FailureKind.INVALID_OUTPUT),
    ]
    [abandoned] = [e for e in final["trace"] if e.event == "task_abandoned"]
    assert abandoned.detail["reason"] == "retry budget exhausted after 3 attempt(s)"
    assert abandoned.detail["cause"] == "verdict"
    assert run_finished(final["trace"]).detail["blocked"] == {"b": ["a"]}
    assert workers.calls_for("b") == []
    assert len(workers.calls_for("a")) == 3


def test_failed_review_keeps_the_result_and_reports_it_unreviewed() -> None:
    workers = keyed({"a": [ok("a")], "b": [ok("b")]})
    judges = judge({"a": [RuntimeError("judge down"), RuntimeError("still down")], "b": [ACCEPT]})
    final = run(CHAIN, workers, retries=2, judge_model=judges)

    assert final["task_status"] == {"a": S.SUCCEEDED, "b": S.SUCCEEDED}
    [review_failure] = final["review_failures"]
    assert (review_failure.task_id, review_failure.kind) == ("a", FailureKind.EXCEPTION)
    assert "a" not in final["verdicts"]
    assert len(judges.calls_for("a")) == 2, "the default budget asks a failed review again once"
    assert len(workers.calls_for("a")) == 1, "a judge failure must not cost a worker retry"
    assert run_finished(final["trace"]).detail["unreviewed"] == ["a"]


def test_run_ends_with_a_final_report_from_the_synthesizer() -> None:
    plan = {"objective": "report", "tasks": [task("a"), task("b"), task("c", "b")]}
    workers = keyed({"a": [ok("a")], "b": [RuntimeError("source offline")]})
    synthesizer = ScriptedModel(
        [{"summary": "a only", "contributions": [{"task_id": "a", "used_for": "everything"}]}]
    )
    settings = OrchestratorSettings(_env_file=None, max_task_retries=0, max_reassignments=0)
    graph = build_graph(
        ScriptedModel([plan]),
        settings,
        worker_model=workers,
        judge_model=AcceptingJudge(),
        synthesizer_model=synthesizer,
    )
    final = asyncio.run(graph.ainvoke({"objective": "report"}, config=run_config(settings)))

    report = final["final_report"]
    assert report.outcome == "partial"
    assert report.summary == "a only"
    assert report.accepted == ("a",)
    assert [(i.kind, i.task_id) for i in report.unresolved] == [
        ("abandoned", "b"),
        ("blocked", "c"),
    ]
    assert [e.event for e in final["trace"][-2:]] == ["run_finished", "run_synthesized"]
    assert len(synthesizer.calls) == 1
