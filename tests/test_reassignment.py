"""Planner reassignment of abandoned tasks: helpers, the scheduler's budget and full graph runs.

Planner, workers and judges are ScriptedModels (deterministic replay, not an LLM). The planner
model replays in call order: the plan first, then one reply per reassignment request.
"""

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any, cast

import pytest
from pydantic import ValidationError

from orchestrator.config import OrchestratorSettings
from orchestrator.graph import build_graph, run_config
from orchestrator.planning import (
    ReassignNode,
    abandon_reason,
    awaiting_reassignment,
    failure_history,
    lineage_origin,
    reassign_abandoned,
    reassigned_to,
    reassignment_messages,
    replace_task,
    replacements_made,
)
from orchestrator.providers import Delayed, Role, ScriptedModel, ScriptedResponse
from orchestrator.schema import (
    FailureKind,
    Reassignment,
    RunOutcome,
    Task,
    TaskFailure,
    TaskStatus,
    TraceEvent,
)
from orchestrator.state import OrchestratorState
from orchestrator.timeline import render_timeline
from orchestrator.tools import ToolRegistry, default_tools
from orchestrator.workers import SchedulerNode, schedule, task_script_key
from tests.factories import AcceptingJudge, ListingSynthesizer, make_plan, make_task

S = TaskStatus


def task(task_id: str, *depends_on: str) -> dict[str, Any]:
    return {
        "id": task_id,
        "title": f"Task {task_id}",
        "instructions": f"Do {task_id}.",
        "depends_on": list(depends_on),
    }


def ok(task_id: str) -> dict[str, Any]:
    return {"summary": f"{task_id} done", "data": {"task": task_id}}


CHAIN = {"objective": "chain", "tasks": [task("a"), task("b", "a")]}
SLOW = Delayed(5.0, {"summary": "too late"})


def run(
    planner_replies: Sequence[ScriptedResponse],
    workers: Mapping[str, Sequence[ScriptedResponse]],
    *,
    plan: Mapping[str, Any] = CHAIN,
    max_reassignments: int = 1,
    planner_max_attempts: int = 1,
    tools: ToolRegistry | None = None,
) -> tuple[dict[str, Any], ScriptedModel, ScriptedModel]:
    planner = ScriptedModel([dict(plan), *planner_replies], name="planner")
    worker_model = ScriptedModel.keyed(workers, key=task_script_key, name="workers")
    settings = OrchestratorSettings(
        _env_file=None,
        worker_timeout_seconds=0.1,
        planner_timeout_seconds=0.5,
        planner_max_attempts=planner_max_attempts,
        max_task_retries=0,
        max_reassignments=max_reassignments,
    )
    graph = build_graph(
        planner,
        settings,
        worker_model=worker_model,
        judge_model=AcceptingJudge(),
        synthesizer_model=ListingSynthesizer(),
        tools=tools,
    )
    final = asyncio.run(
        graph.ainvoke({"objective": plan["objective"]}, config=run_config(settings))
    )
    return final, planner, worker_model


def events(trace: list[TraceEvent], name: str) -> list[TraceEvent]:
    return [e for e in trace if e.event == name]


def record(
    abandoned: str, origin: str, replacement: str | None = None, failure: str | None = None
) -> Reassignment:
    return Reassignment(
        abandoned_id=abandoned,
        origin_id=origin,
        reason="attempt 1 failed",
        replacement_id=replacement,
        failure=failure,
    )


# --- full graph runs -------------------------------------------------------------------------


def test_abandoned_task_is_replaced_and_its_dependant_runs_on_the_replacement() -> None:
    final, planner, workers = run([task("a2")], {"a": [SLOW], "a2": [ok("a2")], "b": [ok("b")]})

    assert final["task_status"] == {"a": S.ABANDONED, "a2": S.SUCCEEDED, "b": S.SUCCEEDED}
    plan = final["plan"]
    assert [t.id for t in plan.tasks] == ["a", "a2", "b"]
    assert plan.tasks[2].depends_on == ("a2",), "b must be re-pointed to the replacement"
    [b_call] = workers.calls_for("b")
    assert "a2 done" in b_call.messages[-1].content
    assert planner.remaining == 0

    [reassigned] = events(final["trace"], "task_reassigned")
    assert (reassigned.node, reassigned.task_id) == ("reassign", "a")
    assert reassigned.detail["abandoned"] == "a"
    assert reassigned.detail["replacement"] == "a2"
    assert reassigned.detail["reason"] == "attempt 1 failed (timeout, TimeoutError): " + (
        "no response within 0.1s"
    )
    assert reassigned.detail["repointed"] == ["b"]
    assert events(final["trace"], "reassignment_failed") == []

    [the_record] = final["reassignments"]
    assert (the_record.abandoned_id, the_record.replacement_id, the_record.origin_id) == (
        "a",
        "a2",
        "a",
    )
    report = final["final_report"]
    assert report.outcome is RunOutcome.COMPLETE
    assert report.accepted == ("a2", "b")
    assert report.unresolved == (), "a reassigned task whose replacement was accepted is resolved"
    assert report.reassignments == (the_record,)
    [synthesized] = events(final["trace"], "run_synthesized")
    assert synthesized.detail["reassigned"] == {"a": "a2"}


def test_other_ready_tasks_wait_for_the_reassignment_and_then_run() -> None:
    plan = {"objective": "x", "tasks": [task("a"), task("c"), task("b", "a"), task("d", "c")]}
    final, _, _ = run(
        [task("a2")],
        {"a": [SLOW], "a2": [ok("a2")], "b": [ok("b")], "c": [ok("c")], "d": [ok("d")]},
        plan=plan,
    )
    nodes = [e.node for e in final["trace"]]
    reassign_at = nodes.index("reassign")
    dispatched_after = [
        e.task_id for e in final["trace"][reassign_at:] if e.event == "task_dispatched"
    ]
    assert dispatched_after == ["a2", "d", "b"]
    assert all(status is S.SUCCEEDED for key, status in final["task_status"].items() if key != "a")


def test_budget_zero_disables_reassignment() -> None:
    final, planner, _ = run([], {"a": [SLOW], "b": [ok("b")]}, max_reassignments=0)

    assert final["task_status"] == {"a": S.ABANDONED, "b": S.PENDING}
    assert len(planner.calls) == 1, "only the plan is requested"
    assert final.get("reassignments", []) == []
    assert events(final["trace"], "task_reassigned") == []
    assert events(final["trace"], "reassignment_failed") == []
    assert "reassign" not in [e.node for e in final["trace"]]
    report = final["final_report"]
    assert [(i.kind, i.task_id) for i in report.unresolved] == [
        ("abandoned", "a"),
        ("blocked", "b"),
    ]
    assert report.reassignments == ()


def test_a_replacement_that_also_fails_is_not_replaced_again_with_budget_one() -> None:
    final, planner, workers = run([task("a2")], {"a": [SLOW], "a2": [SLOW], "b": [ok("b")]})

    assert final["task_status"] == {"a": S.ABANDONED, "a2": S.ABANDONED, "b": S.PENDING}
    assert len(planner.calls) == 2, "the plan and one reassignment, never a second one"
    assert workers.calls_for("b") == []
    [failed] = events(final["trace"], "reassignment_failed")
    assert (failed.node, failed.task_id) == ("scheduler", "a2")
    assert failed.detail["origin"] == "a"
    assert failed.detail["failure"] == (
        "reassignment budget spent: 1 of 1 replacement(s) already made for 'a'"
    )
    assert [(r.abandoned_id, r.replacement_id, r.origin_id) for r in final["reassignments"]] == [
        ("a", "a2", "a"),
        ("a2", None, "a"),
    ]
    report = final["final_report"]
    assert report.outcome is RunOutcome.FAILED
    assert [(i.kind, i.task_id, i.detail) for i in report.unresolved] == [
        ("abandoned", "a2", "attempt 1 failed (timeout, TimeoutError): no response within 0.1s"),
        ("blocked", "b", "not run: depends on abandoned a2"),
    ]
    assert len(report.reassignments) == 2


def test_lineage_budget_bounds_a_chain_of_failing_replacements() -> None:
    final, planner, _ = run(
        [task("a2"), task("a3")],
        {"a": [SLOW], "a2": [SLOW], "a3": [SLOW], "b": [ok("b")]},
        max_reassignments=2,
    )
    assert len(planner.calls) == 3
    assert [(r.abandoned_id, r.replacement_id) for r in final["reassignments"]] == [
        ("a", "a2"),
        ("a2", "a3"),
        ("a3", None),
    ]
    assert {r.origin_id for r in final["reassignments"]} == {"a"}
    assert final["plan"].tasks[-1].depends_on == ("a3",)
    assert final["task_status"]["b"] is S.PENDING


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ({"id": "a2", "title": "x"}, "invalid_output: InvalidModelOutputError: "),
        (RuntimeError("planner down"), "exception: RuntimeError: planner down"),
        (TimeoutError("socket timed out"), "exception: TimeoutError: socket timed out"),
        (Delayed(30, task("a2")), "timeout: no replacement within 0.5s"),
        (task("b"), "invalid_replacement: task id 'b' is already used in the plan"),
        (task("a2", "a"), "invalid_replacement: depends on abandoned task 'a'"),
        (task("a2", "b"), "invalid_replacement: dependency cycle: "),
        (task("a2", "zzz"), "invalid_replacement: task 'a2' depends on unknown task 'zzz'"),
    ],
)
def test_unusable_planner_reply_fails_the_reassignment_and_keeps_todays_behaviour(
    reply: ScriptedResponse, expected: str
) -> None:
    final, planner, workers = run([reply], {"a": [SLOW], "b": [ok("b")]})

    assert final["task_status"] == {"a": S.ABANDONED, "b": S.PENDING}
    assert [t.id for t in final["plan"].tasks] == ["a", "b"], "the plan is unchanged"
    assert len(planner.calls) == 2, "one attempt allowed: not asked again"
    assert workers.calls_for("b") == []
    [failed] = events(final["trace"], "reassignment_failed")
    assert (failed.node, failed.task_id) == ("reassign", "a")
    assert str(failed.detail["failure"]).startswith(expected)
    [the_record] = final["reassignments"]
    assert the_record.replacement_id is None
    report = final["final_report"]
    assert [(i.kind, i.task_id) for i in report.unresolved] == [
        ("abandoned", "a"),
        ("blocked", "b"),
    ]
    assert report.reassignments == (the_record,)


@pytest.mark.parametrize(
    ("reply", "why", "sent_back"),
    [
        ({"id": "a2", "title": "x"}, "invalid_output: ", "instructions"),
        (task("b"), "invalid_replacement: ", "- task id 'b' is already used in the plan"),
        (RuntimeError("planner down"), "exception: RuntimeError: planner down", None),
        (Delayed(30, task("a2")), "timeout: no replacement within 0.5s", None),
    ],
)
def test_a_failed_replacement_is_asked_again_and_the_next_one_runs(
    reply: ScriptedResponse, why: str, sent_back: str | None
) -> None:
    final, planner, _ = run(
        [reply, task("a2")],
        {"a": [SLOW], "a2": [ok("a2")], "b": [ok("b")]},
        planner_max_attempts=2,
    )

    assert final["task_status"] == {"a": S.ABANDONED, "a2": S.SUCCEEDED, "b": S.SUCCEEDED}
    assert final["final_report"].outcome is RunOutcome.COMPLETE
    [asked_again] = events(final["trace"], "reassignment_attempt_failed")
    assert (asked_again.node, asked_again.task_id) == ("reassign", "a")
    assert asked_again.detail["planner_attempt"] == 1
    assert str(asked_again.detail["failure"]).startswith(why)
    assert len(events(final["trace"], "task_reassigned")) == 1
    assert events(final["trace"], "reassignment_failed") == []
    [the_record] = final["reassignments"]
    assert the_record.accepted, "the failed call is in the trace, not a reassignment of its own"

    _, first, second = planner.calls
    if sent_back is None:
        assert second.messages == first.messages, "nothing to correct: the same request again"
    else:
        assert second.messages[: len(first.messages)] == first.messages
        rejected, feedback = second.messages[len(first.messages) :]
        assert (rejected.role, feedback.role) == (Role.ASSISTANT, Role.USER)
        assert sent_back in feedback.content
    timeline = render_timeline(cast(OrchestratorState, final))
    assert "a: replacement attempt 1 FAILED, asking again" in timeline


def test_reassignment_fails_with_the_last_reason_when_every_attempt_does() -> None:
    final, planner, _ = run(
        [task("b"), RuntimeError("planner down")],
        {"a": [SLOW], "b": [ok("b")]},
        planner_max_attempts=2,
    )

    assert final["task_status"] == {"a": S.ABANDONED, "b": S.PENDING}
    assert len(planner.calls) == 3, "the plan and two tries at a replacement"
    assert len(events(final["trace"], "reassignment_attempt_failed")) == 1
    [failed] = events(final["trace"], "reassignment_failed")
    assert failed.detail["planner_attempt"] == 2
    [the_record] = final["reassignments"]
    assert the_record.failure == "exception: RuntimeError: planner down"
    timeline = render_timeline(cast(OrchestratorState, final))
    assert "a: reassignment FAILED after 2 attempt(s)" in timeline


def test_asking_again_does_not_use_up_the_reassignment_budget() -> None:
    final, _, _ = run(
        [task("b"), task("a2"), task("b"), task("a3")],
        {"a": [SLOW], "a2": [SLOW], "a3": [ok("a3")], "b": [ok("b")]},
        max_reassignments=2,
        planner_max_attempts=2,
    )
    assert reassigned_to(final["reassignments"]) == {"a": "a2", "a2": "a3"}
    assert final["task_status"]["b"] is S.SUCCEEDED


def test_planner_is_given_the_objective_task_and_failure_history() -> None:
    plan = {"objective": "find prices", "tasks": [task("a"), task("b", "a")]}
    _, planner, _ = run(
        [task("a2")],
        {"a": [RuntimeError("feed offline")], "a2": [ok("a2")], "b": [ok("b")]},
        plan=plan,
    )
    request = planner.calls[1]
    assert request.schema_name == "Task"
    prompt = request.messages[-1].content
    assert prompt.startswith("Objective:\nfind prices")
    assert '"id": "a"' in prompt
    assert '"status": "abandoned"' in prompt
    assert "- attempt 1 failed (exception, RuntimeError): feed offline" in prompt
    assert prompt.endswith("Tasks that will depend on the replacement: b")


def test_a_replacement_with_an_unregistered_tool_is_sent_back_and_corrected() -> None:
    final, planner, _ = run(
        [
            {**task("a2"), "required_tools": ["search", "calculator"]},
            {**task("a2"), "required_tools": ["calculator"]},
        ],
        {"a": [SLOW], "a2": [{"output": ok("a2")}], "b": [ok("b")]},
        planner_max_attempts=2,
        tools=default_tools(),
    )

    assert final["task_status"] == {"a": S.ABANDONED, "a2": S.SUCCEEDED, "b": S.SUCCEEDED}
    assert final["plan"].tasks[1].required_tools == ("calculator",)
    problem = "task 'a2' requires unknown tool 'search' (available: calculator, date_calculator)"
    [again] = events(final["trace"], "reassignment_attempt_failed")
    assert again.detail["failure"] == f"invalid_replacement: {problem}"
    first, second = planner.calls[1:]
    assert "Tools workers can call" in first.messages[-1].content
    assert "- calculator: " in first.messages[-1].content
    assert second.messages[-1].content.startswith(f"That replacement was rejected:\n- {problem}\n")


def test_a_replacement_that_keeps_naming_an_unregistered_tool_is_not_used() -> None:
    reply = {**task("a"), "required_tools": ["search"]}
    final, planner, workers = run(
        [reply, reply],
        {"a": [SLOW]},
        planner_max_attempts=2,
        tools=default_tools(),
    )

    assert final["task_status"] == {"a": S.ABANDONED, "b": S.PENDING}
    assert len(planner.calls) == 3
    assert len(workers.calls) == 1, "no worker ran for the refused replacement"
    [failed] = final["reassignments"]
    assert failed.failure is not None
    assert "task id 'a' is already used in the plan; task 'a' requires unknown" in failed.failure
    assert final["final_report"].outcome is not RunOutcome.COMPLETE


def test_without_a_registry_a_replacement_may_name_any_tool() -> None:
    final, planner, _ = run(
        [{**task("a2"), "required_tools": ["search"]}],
        {"a": [SLOW], "a2": [ok("a2")], "b": [ok("b")]},
    )
    assert final["task_status"]["a2"] is S.SUCCEEDED
    assert "Tools workers can call" not in planner.calls[1].messages[-1].content


# --- scheduler decisions -------------------------------------------------------------------


def abandoned_state(reassignments: list[Reassignment] | None = None) -> OrchestratorState:
    return OrchestratorState(
        objective="x",
        plan=make_plan([make_task("a"), make_task("b", "a")]),
        task_status={"a": S.ABANDONED, "b": S.PENDING},
        task_failures=[
            TaskFailure(
                task_id="a", attempt=1, kind=FailureKind.TIMEOUT, error_type="E", message="m"
            )
        ],
        reassignments=reassignments or [],
    )


def test_scheduler_hands_an_abandoned_task_to_the_planner_and_dispatches_nothing() -> None:
    update = schedule(abandoned_state(), max_attempts=1, max_reassignments=1)
    assert update == {"task_status": {}, "reassignments": [], "trace": []}


def test_scheduler_records_a_spent_budget_and_finishes_the_run() -> None:
    current = abandoned_state()
    current["plan"] = make_plan([make_task("x"), make_task("a"), make_task("b", "a")])
    current["task_status"] = {"x": S.SUCCEEDED, "a": S.ABANDONED, "b": S.PENDING}
    current["reassignments"] = [record("x", "x", replacement="a")]
    update = schedule(current, max_attempts=1, max_reassignments=1)

    [failed_record] = update["reassignments"]
    assert (failed_record.abandoned_id, failed_record.origin_id) == ("a", "x")
    assert failed_record.reason == "attempt 1 failed (timeout, E): m"
    failed, finished = update["trace"]
    assert (failed.event, failed.task_id) == ("reassignment_failed", "a")
    assert finished.event == "run_finished"


def test_scheduler_ignores_tasks_that_already_have_a_record() -> None:
    current = abandoned_state([record("a", "a", failure="planner down")])
    [finished] = schedule(current, max_attempts=1, max_reassignments=1)["trace"]
    assert finished.detail["blocked"] == {"b": ["a"]}


def test_negative_reassignment_budget_is_rejected() -> None:
    with pytest.raises(ValueError, match="must not be negative"):
        schedule(abandoned_state(), max_attempts=1, max_reassignments=-1)
    with pytest.raises(ValueError, match="must not be negative"):
        SchedulerNode(max_task_retries=0, max_reassignments=-1)


# --- helpers -------------------------------------------------------------------------------


def test_lineage_helpers() -> None:
    records = [record("a", "a", "a2"), record("a2", "a", "a3"), record("c", "c", failure="x")]
    assert lineage_origin(records, "a3") == "a"
    assert lineage_origin(records, "a") == "a"
    assert lineage_origin(records, "zzz") == "zzz"
    assert replacements_made(records, "a") == 2
    assert replacements_made(records, "c") == 0
    assert reassigned_to(records) == {"a": "a2", "a2": "a3"}

    plan = make_plan([make_task("a"), make_task("a2"), make_task("c")])
    statuses = {"a": S.ABANDONED, "a2": S.ABANDONED, "c": S.ABANDONED}
    assert awaiting_reassignment(plan, statuses, records[:1]) == ["a2", "c"]


def test_replace_task_repoints_dependencies_and_context_keys() -> None:
    plan = make_plan(
        [
            make_task("a"),
            make_task("b", "a"),
            Task(id="c", title="C", instructions="c", depends_on=("b",), context_keys=("a",)),
        ]
    )
    new_plan, problems = replace_task(
        plan, {"a": S.ABANDONED}, "a", Task(id="a2", title="A2", instructions="other way")
    )
    assert problems == []
    assert new_plan is not None
    assert [t.id for t in new_plan.tasks] == ["a", "a2", "b", "c"]
    assert new_plan.tasks[2].depends_on == ("a2",)
    assert new_plan.tasks[3].context_keys == ("a2",)
    assert new_plan.tasks[0] == plan.tasks[0], "the abandoned task stays in the plan unchanged"


def test_failure_history_lists_failures_and_rejections_in_attempt_order() -> None:
    current = abandoned_state()
    current["task_failures"] = [
        TaskFailure(task_id="a", attempt=2, kind=FailureKind.TIMEOUT, error_type="E", message="m")
    ]
    current["trace"] = [
        TraceEvent(
            node="judge",
            event="result_rejected",
            task_id="a",
            detail={"attempt": 1, "decision": "revise", "reasons": ["cite", "units"]},
        ),
        TraceEvent(node="judge", event="result_rejected", task_id="b", detail={"attempt": 1}),
    ]
    assert failure_history(current, "a") == [
        "attempt 1 rejected by the judge (revise): cite; units",
        "attempt 2 failed (timeout, E): m",
    ]
    assert abandon_reason(current, "a") == "attempt 2 failed (timeout, E): m"
    plan = current["plan"]
    assert plan is not None
    messages = reassignment_messages(plan, {"a": S.ABANDONED}, plan.tasks[0], [])
    assert "- none recorded" in messages[-1].content


def test_reassign_node_without_a_plan_changes_nothing() -> None:
    update = asyncio.run(
        reassign_abandoned(
            OrchestratorState(objective="x"),
            model=ScriptedModel([]),
            max_attempts=1,
            timeout_seconds=5,
        )
    )
    assert update == {"plan": None, "task_status": {}, "reassignments": [], "trace": []}


def test_reassign_node_limits_must_be_positive() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        ReassignNode(ScriptedModel([]), max_attempts=1, timeout_seconds=0)
    with pytest.raises(ValueError, match="at least 1"):
        ReassignNode(ScriptedModel([]), max_attempts=0, timeout_seconds=1)


def test_reassignment_record_needs_exactly_one_outcome() -> None:
    with pytest.raises(ValidationError, match="exactly one"):
        Reassignment(abandoned_id="a", origin_id="a", reason="r")
    with pytest.raises(ValidationError, match="exactly one"):
        Reassignment(abandoned_id="a", origin_id="a", reason="r", replacement_id="b", failure="f")
    assert record("a", "a", replacement="b").accepted
    assert not record("a", "a", failure="f").accepted
