import asyncio
import json
from typing import Any

import pytest

from orchestrator.config import OrchestratorSettings
from orchestrator.graph import build_graph, run_config
from orchestrator.planning.planner import PlannerNode, plan_objective
from orchestrator.providers import Delayed, Role, ScriptedModel, ScriptedResponse
from orchestrator.schema import PlannerFailureKind, TaskStatus, TraceEvent
from orchestrator.workers import task_script_key
from tests.factories import AcceptingJudge, ListingSynthesizer

OBJECTIVE = "Compare three vector databases and recommend one"

VALID_PLAN: dict[str, Any] = {
    "objective": OBJECTIVE,
    "tasks": [
        {"id": "research", "title": "Research", "instructions": "Collect facts."},
        {"id": "benchmark", "title": "Benchmark", "instructions": "Compare numbers."},
        {
            "id": "recommend",
            "title": "Recommend",
            "instructions": "Pick one.",
            "depends_on": ["research", "benchmark"],
            "context_keys": ["research", "benchmark"],
        },
    ],
}

CYCLIC_PLAN: dict[str, Any] = {
    "objective": OBJECTIVE,
    "tasks": [
        {"id": "a", "title": "A", "instructions": "a", "depends_on": ["c"]},
        {"id": "b", "title": "B", "instructions": "b", "depends_on": ["a"]},
        {"id": "c", "title": "C", "instructions": "c", "depends_on": ["b"]},
    ],
}


def run(
    responses: list[ScriptedResponse], settings: OrchestratorSettings
) -> tuple[dict[str, Any], ScriptedModel]:
    """Run the full graph; workers get their own model so the planner script is not consumed."""
    model = ScriptedModel(responses)
    workers = ScriptedModel.keyed(
        {task["id"]: [{"summary": f"{task['id']} done"}] for task in VALID_PLAN["tasks"]},
        key=task_script_key,
    )
    graph = build_graph(
        model,
        settings,
        worker_model=workers,
        judge_model=AcceptingJudge(),
        synthesizer_model=ListingSynthesizer(),
    )
    final = asyncio.run(graph.ainvoke({"objective": OBJECTIVE}, config=run_config(settings)))
    return final, model


def planner_events(trace: list[TraceEvent]) -> list[str]:
    return [event.event for event in trace if event.node == "planner"]


def test_graph_compiles_with_all_nodes(
    settings: OrchestratorSettings,
) -> None:
    graph = build_graph(ScriptedModel([]), settings)
    assert set(graph.get_graph().nodes) == {
        "__start__",
        "planner",
        "scheduler",
        "worker",
        "judge",
        "reassign",
        "synthesizer",
        "__end__",
    }


def test_run_config_sets_recursion_limit(settings: OrchestratorSettings) -> None:
    assert run_config(settings)["recursion_limit"] == settings.max_graph_steps


def test_valid_plan_is_accepted(settings: OrchestratorSettings) -> None:
    final, model = run([json.dumps(VALID_PLAN)], settings)

    plan = final["plan"]
    assert plan is not None
    assert [task.id for task in plan.tasks] == ["research", "benchmark", "recommend"]
    assert final["planner_failures"] == []
    assert planner_events(final["trace"]) == ["planning_started", "plan_accepted"]
    # The accepted plan's tasks were then run by the workers.
    assert final["task_status"] == dict.fromkeys(
        ["research", "benchmark", "recommend"], TaskStatus.SUCCEEDED
    )
    assert model.calls[0].schema_name == "Plan"
    assert OBJECTIVE in model.calls[0].messages[-1].content


def test_invalid_json_is_recorded_then_reasked(settings: OrchestratorSettings) -> None:
    final, model = run(["this is not json", VALID_PLAN], settings)

    assert final["plan"] is not None
    [failure] = final["planner_failures"]
    assert failure.attempt == 1
    assert failure.kind is PlannerFailureKind.INVALID_OUTPUT
    assert failure.error_type == "InvalidModelOutputError"
    assert failure.details

    retry_messages = model.calls[1].messages
    assert retry_messages[-2].role is Role.ASSISTANT
    assert retry_messages[-2].content == "this is not json"
    assert retry_messages[-1].content.startswith("That plan was rejected")
    assert planner_events(final["trace"]) == [
        "planning_started",
        "plan_rejected",
        "plan_accepted",
    ]


def test_invalid_json_on_every_attempt_yields_no_plan(settings: OrchestratorSettings) -> None:
    final, model = run(["{", '{"objective": "x"}'], settings)

    assert final["plan"] is None
    assert final["task_status"] == {}
    assert [f.attempt for f in final["planner_failures"]] == [1, 2]
    assert all(f.kind is PlannerFailureKind.INVALID_OUTPUT for f in final["planner_failures"])
    assert any("tasks" in d for d in final["planner_failures"][1].details)
    assert [e.event for e in final["trace"][-2:]] == ["planning_failed", "run_synthesized"]
    assert final["final_report"].outcome == "failed"
    assert model.remaining == 0


def test_cyclic_plan_is_rejected_with_cycle_path(settings: OrchestratorSettings) -> None:
    final, model = run([CYCLIC_PLAN, CYCLIC_PLAN], settings)

    assert final["plan"] is None
    failure = final["planner_failures"][0]
    assert failure.kind is PlannerFailureKind.INVALID_PLAN
    assert failure.error_type == "PlanValidationError"
    assert failure.details == ("dependency cycle: a -> c -> b -> a",)
    assert "dependency cycle: a -> c -> b -> a" in model.calls[1].messages[-1].content


def test_cyclic_plan_then_valid_plan(settings: OrchestratorSettings) -> None:
    final, _ = run([CYCLIC_PLAN, VALID_PLAN], settings)
    assert final["plan"] is not None
    assert [f.kind for f in final["planner_failures"]] == [PlannerFailureKind.INVALID_PLAN]


def test_provider_exception_is_recorded_not_raised(settings: OrchestratorSettings) -> None:
    final, model = run([TimeoutError("provider timed out"), VALID_PLAN], settings)

    assert final["plan"] is not None
    [failure] = final["planner_failures"]
    assert failure.kind is PlannerFailureKind.EXCEPTION
    assert failure.error_type == "TimeoutError"
    assert failure.message == "provider timed out"
    assert model.calls[1].messages == model.calls[0].messages


def test_a_slow_plan_is_cancelled_and_the_next_attempt_can_succeed() -> None:
    settings = OrchestratorSettings(_env_file=None, planner_timeout_seconds=0.5)
    final, model = run([Delayed(30, VALID_PLAN), VALID_PLAN], settings)

    assert final["plan"] is not None
    [failure] = final["planner_failures"]
    assert failure.kind is PlannerFailureKind.TIMEOUT
    assert failure.error_type == "TimeoutError"
    assert failure.message == "no plan within 0.5s"
    assert model.calls[1].messages == model.calls[0].messages, "there is no reply to correct"
    assert planner_events(final["trace"]) == ["planning_started", "plan_rejected", "plan_accepted"]


def test_a_planner_that_is_always_too_slow_ends_the_run_as_failed() -> None:
    settings = OrchestratorSettings(
        _env_file=None, planner_timeout_seconds=0.05, planner_max_attempts=2
    )
    final, model = run([Delayed(30, VALID_PLAN)] * 2, settings)

    assert final["plan"] is None
    assert [f.kind for f in final["planner_failures"]] == [PlannerFailureKind.TIMEOUT] * 2
    assert model.remaining == 0
    report = final["final_report"]
    assert report.outcome == "failed"
    assert "no plan within 0.05s" in report.unresolved[0].detail


def test_attempts_are_bounded_by_settings() -> None:
    settings = OrchestratorSettings(_env_file=None, planner_max_attempts=1)
    final, model = run(["{", VALID_PLAN], settings)
    assert final["plan"] is None
    assert len(final["planner_failures"]) == 1
    assert model.remaining == 1


@pytest.mark.parametrize("attempts", [0, -1])
def test_max_attempts_must_be_positive(attempts: int) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        PlannerNode(ScriptedModel([]), max_attempts=attempts, timeout_seconds=5)
    with pytest.raises(ValueError, match="at least 1"):
        asyncio.run(
            plan_objective(
                OBJECTIVE, model=ScriptedModel([]), max_attempts=attempts, timeout_seconds=5
            )
        )


@pytest.mark.parametrize("timeout", [0, -1])
def test_timeout_must_be_positive(timeout: float) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        PlannerNode(ScriptedModel([]), max_attempts=1, timeout_seconds=timeout)
    with pytest.raises(ValueError, match="must be positive"):
        asyncio.run(
            plan_objective(
                OBJECTIVE, model=ScriptedModel([]), max_attempts=1, timeout_seconds=timeout
            )
        )
