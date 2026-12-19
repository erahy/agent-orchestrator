"""Workers with tools (ADR 0010): the bounded loop of turns, refusals as data, and the timeout.

Models are ScriptedModel (deterministic replay, not an LLM); the calculator is the real tool.
"""

import asyncio
from typing import Any

import pytest
from pydantic import BaseModel, JsonValue, ValidationError

from orchestrator.config import OrchestratorSettings
from orchestrator.graph import build_graph, run_config
from orchestrator.planning.planner import plan_objective
from orchestrator.providers import Delayed, Role, ScriptedModel, ScriptedResponse
from orchestrator.schema import FailureKind, PlannerFailureKind, Task, TaskStatus, WorkerResult
from orchestrator.timeline import render_timeline
from orchestrator.tools import Calculator, Tool, ToolRegistry, default_tools
from orchestrator.workers import WorkerInput, WorkerNode, run_worker_attempt, task_script_key
from tests.factories import AcceptingJudge, ListingSynthesizer

TASK = Task(
    id="cost",
    title="Yearly cost",
    instructions="Compute the yearly cost of 1050 per month.",
    required_tools=("calculator",),
)


class EchoInput(BaseModel):
    text: str


class Echo(Tool[EchoInput]):
    name = "echo"
    description = "Returns its input."
    input_model = EchoInput

    async def run(self, arguments: EchoInput) -> JsonValue:
        return arguments.text


class BrokenInput(BaseModel):
    pass


class Broken(Tool[BrokenInput]):
    name = "broken"
    description = "Always raises."
    input_model = BrokenInput

    async def run(self, arguments: BrokenInput) -> JsonValue:
        raise RuntimeError("disk on fire")


TOOLS = ToolRegistry([Calculator(), Echo(), Broken()])


def call(tool: str, **arguments: JsonValue) -> dict[str, JsonValue]:
    return {"tool_call": {"tool": tool, "arguments": arguments}}


def done(summary: str = "12600 per year", **data: JsonValue) -> dict[str, JsonValue]:
    return {"output": {"summary": summary, "data": data}}


def attempt(
    *responses: ScriptedResponse,
    task: Task = TASK,
    tools: ToolRegistry | None = TOOLS,
    max_tool_calls: int = 5,
    timeout: float = 1.0,
) -> tuple[Any, ScriptedModel]:
    model = ScriptedModel(responses)
    payload = WorkerInput(task=task, attempt=1, upstream={}, feedback=())
    update = asyncio.run(
        run_worker_attempt(
            payload,
            model=model,
            timeout_seconds=timeout,
            tools=tools,
            max_tool_calls=max_tool_calls,
        )
    )
    return update, model


def events(update: Any) -> list[str]:
    return [event.event for event in update["trace"]]


def test_tool_result_is_sent_back_and_the_output_ends_the_attempt() -> None:
    update, model = attempt(call("calculator", expression="1050 * 12"), done(total=12600))

    assert update["task_status"] == {"cost": TaskStatus.SUCCEEDED}
    assert update["results"]["cost"] == WorkerResult(
        task_id="cost", attempt=1, summary="12600 per year", data={"total": 12600}
    )
    assert events(update) == ["attempt_started", "tool_called", "attempt_succeeded"]
    called = update["trace"][1]
    assert called.task_id == "cost"
    assert called.detail == {
        "attempt": 1,
        "call": 1,
        "tool": "calculator",
        "arguments": {"expression": "1050 * 12"},
        "result": {"value": 12600},
    }
    assert update["trace"][0].detail["usable_tools"] == ["calculator"]

    assert [c.schema_name for c in model.calls] == ["WorkerTurn", "WorkerTurn"]
    second = model.calls[1].messages
    assert second[-2].role is Role.ASSISTANT
    assert '"tool":"calculator"' in second[-2].content
    assert second[-1].role is Role.USER
    assert second[-1].content == "Tool 'calculator', call 1 of 5 result:\n" + '{"value": 12600}'


def test_first_request_describes_the_usable_tools_and_how_to_call_them() -> None:
    task = TASK.model_copy(update={"required_tools": ("calculator", "search")})
    _, model = attempt(done(), task=task)

    prompt = model.calls[0].messages[-1].content
    assert prompt.splitlines()[0] == "Task id: cost"
    assert "Allowed tools:\n- calculator: Evaluates one arithmetic expression" in prompt
    assert "not available here: search" in prompt
    assert "reply with tool_call set" in prompt
    assert "echo" not in prompt


@pytest.mark.parametrize(
    ("response", "reason", "message"),
    [
        (call("echo", text="hi"), "not_allowed", "'echo' is not allowed for this task"),
        (call("search", q="x"), "not_allowed", "allowed: calculator"),
        (call("calculator"), "invalid_arguments", "expression: Field required"),
        (call("calculator", expression="1 / 0"), "tool_error", "division by zero"),
    ],
)
def test_tool_problems_are_reported_to_the_model_and_the_attempt_goes_on(
    response: ScriptedResponse, reason: str, message: str
) -> None:
    update, model = attempt(response, done())

    assert update["task_status"] == {"cost": TaskStatus.SUCCEEDED}
    assert events(update) == ["attempt_started", "tool_failed", "attempt_succeeded"]
    failed = update["trace"][1].detail
    assert failed["reason"] == reason
    assert message in str(failed["message"])
    assert "result" not in failed
    reply = model.calls[1].messages[-1].content
    assert reply.startswith(f"Tool {failed['tool']!r}, call 1 of 5 failed ({reason}): ")
    assert message in reply


def test_an_unexpected_tool_exception_is_reported_not_raised() -> None:
    task = TASK.model_copy(update={"required_tools": ("broken",)})
    update, model = attempt(call("broken"), done(), task=task)

    assert update["task_status"] == {"cost": TaskStatus.SUCCEEDED}
    assert update["trace"][1].detail["reason"] == "exception"
    assert "RuntimeError: disk on fire" in model.calls[1].messages[-1].content


def test_after_the_budget_the_model_must_return_its_output() -> None:
    update, model = attempt(
        call("calculator", expression="1 + 1"),
        call("echo", text="refused calls count too"),
        {"summary": "2"},
        max_tool_calls=2,
    )

    assert update["task_status"] == {"cost": TaskStatus.SUCCEEDED}
    assert events(update) == ["attempt_started", "tool_called", "tool_failed", "attempt_succeeded"]
    assert [c.schema_name for c in model.calls] == ["WorkerTurn", "WorkerTurn", "WorkerOutput"]
    assert "You have used all 2 tool calls" in model.calls[2].messages[-1].content


def test_a_tool_call_after_the_budget_is_invalid_output() -> None:
    update, _ = attempt(
        call("calculator", expression="1"), call("calculator", expression="2"), max_tool_calls=1
    )

    [failure] = update["task_failures"]
    assert failure.kind is FailureKind.INVALID_OUTPUT
    assert events(update) == ["attempt_started", "tool_called", "attempt_failed"]


@pytest.mark.parametrize(
    "response",
    [
        {**call("calculator", expression="1"), **done()},
        {},
    ],
)
def test_a_turn_must_set_exactly_one_field(response: ScriptedResponse) -> None:
    update, _ = attempt(response)

    [failure] = update["task_failures"]
    assert failure.kind is FailureKind.INVALID_OUTPUT
    assert "set exactly one of tool_call or output" in failure.message


def test_timeout_covers_the_whole_loop_and_keeps_the_calls_made() -> None:
    update, _ = attempt(call("calculator", expression="2 * 3"), Delayed(10.0, done()), timeout=0.1)

    [failure] = update["task_failures"]
    assert failure.kind is FailureKind.TIMEOUT
    assert events(update) == ["attempt_started", "tool_called", "attempt_failed"]


def test_without_a_usable_tool_the_worker_makes_one_plain_call() -> None:
    task = TASK.model_copy(update={"required_tools": ("search",)})
    update, model = attempt({"summary": "no tool needed"}, task=task)

    assert update["task_status"] == {"cost": TaskStatus.SUCCEEDED}
    assert [c.schema_name for c in model.calls] == ["WorkerOutput"]
    assert (
        "Allowed tools: none; not available here: search\n" in model.calls[0].messages[-1].content
    )


def test_without_a_registry_tool_names_stay_text() -> None:
    _, model = attempt({"summary": "no tool needed"}, tools=None)

    assert [c.schema_name for c in model.calls] == ["WorkerOutput"]
    assert "Allowed tools: calculator\n" in model.calls[0].messages[-1].content


def test_long_results_are_cut_in_the_trace_but_not_for_the_model() -> None:
    task = TASK.model_copy(update={"required_tools": ("echo",)})
    update, model = attempt(call("echo", text="x" * 600), done(), task=task)

    traced = update["trace"][1].detail["result"]
    assert isinstance(traced, str)
    assert len(traced) == 500
    assert "x" * 600 in model.calls[1].messages[-1].content


@pytest.mark.parametrize("limit", [0, -1])
def test_tool_call_limit_must_be_positive(limit: int) -> None:
    with pytest.raises(ValueError, match="max_tool_calls"):
        WorkerNode(ScriptedModel([]), timeout_seconds=1.0, max_tool_calls=limit)
    with pytest.raises(ValueError, match="max_tool_calls"):
        attempt(done(), max_tool_calls=limit)


def test_planner_lists_the_tools_and_rejects_unknown_ones() -> None:
    plan_with = {
        "objective": "o",
        "tasks": [{"id": "a", "title": "A", "instructions": "Do a.", "required_tools": ["search"]}],
    }
    fixed = {
        "objective": "o",
        "tasks": [
            {"id": "a", "title": "A", "instructions": "Do a.", "required_tools": ["calculator"]}
        ],
    }
    model = ScriptedModel([plan_with, fixed])
    update = asyncio.run(
        plan_objective("o", model=model, max_attempts=2, timeout_seconds=5, tools=default_tools())
    )

    assert update["plan"] is not None
    assert update["plan"].tasks[0].required_tools == ("calculator",)
    [failure] = update["planner_failures"]
    assert failure.kind is PlannerFailureKind.INVALID_PLAN
    assert failure.details == (
        "task 'a' requires unknown tool 'search' (available: calculator, date_calculator)",
    )
    first_request = model.calls[0].messages[-1].content
    assert "Tools workers can call" in first_request
    assert "- calculator: Evaluates one arithmetic expression" in first_request
    assert "- date_calculator: Calendar arithmetic." in first_request
    assert "unknown tool 'search'" in model.calls[1].messages[-1].content


def test_planner_without_a_registry_accepts_any_tool_name() -> None:
    plan = {
        "objective": "o",
        "tasks": [{"id": "a", "title": "A", "instructions": "Do a.", "required_tools": ["search"]}],
    }
    model = ScriptedModel([plan])
    update = asyncio.run(plan_objective("o", model=model, max_attempts=1, timeout_seconds=5))

    assert update["plan"] is not None
    assert model.calls[0].messages[-1].content == "Objective:\no"


def test_graph_run_with_tools_end_to_end() -> None:
    settings = OrchestratorSettings(_env_file=None, max_tool_calls=3, max_reassignments=0)
    plan = {
        "objective": "Yearly cost and a check",
        "tasks": [
            {
                "id": "cost",
                "title": "Yearly cost",
                "instructions": "Multiply the monthly cost by 12.",
                "required_tools": ["calculator"],
            },
            {
                "id": "check",
                "title": "Check",
                "instructions": "State whether the yearly cost is under 13000.",
                "depends_on": ["cost"],
            },
        ],
    }
    workers = ScriptedModel.keyed(
        {
            "cost": [call("calculator", expression="1050 * 12"), done(total=12600)],
            "check": [{"summary": "12600 is under 13000", "data": {"under": True}}],
        },
        key=task_script_key,
        name="workers",
    )
    graph = build_graph(
        ScriptedModel([plan]),
        settings,
        worker_model=workers,
        judge_model=AcceptingJudge(),
        synthesizer_model=ListingSynthesizer(),
        tools=default_tools(),
    )
    final = asyncio.run(
        graph.ainvoke({"objective": plan["objective"]}, config=run_config(settings))
    )

    assert final["task_status"] == {"cost": TaskStatus.SUCCEEDED, "check": TaskStatus.SUCCEEDED}
    assert final["results"]["cost"].data == {"total": 12600}
    assert [c.schema_name for c in workers.calls_for("cost")] == ["WorkerTurn", "WorkerTurn"]
    assert [c.schema_name for c in workers.calls_for("check")] == ["WorkerOutput"]
    assert final["final_report"].outcome.value == "complete"
    assert [e.event for e in final["trace"] if e.event.startswith("tool_")] == ["tool_called"]

    timeline = render_timeline(final)
    assert "cost attempt 1 called calculator" in timeline
    assert 'arguments: {"expression": "1050 * 12"}' in timeline
    assert 'result: {"value": 12600}' in timeline


def test_one_attempt_can_use_both_default_tools() -> None:
    task = TASK.model_copy(update={"required_tools": ("date_calculator", "calculator")})
    update, model = attempt(
        call("date_calculator", start="2026-12-03", end="2027-01-14"),
        call("calculator", expression="42 * 350"),
        done(total=14700),
        task=task,
        tools=default_tools(),
    )

    calls = [event for event in update["trace"] if event.event == "tool_called"]
    assert [(event.detail["tool"], event.detail["call"]) for event in calls] == [
        ("date_calculator", 1),
        ("calculator", 2),
    ]
    assert calls[0].detail["result"] == {
        "days": 42,
        "start_weekday": "Thursday",
        "end_weekday": "Thursday",
    }
    prompt = model.calls[0].messages[-1].content
    assert prompt.index("- date_calculator:") < prompt.index("- calculator:")
    assert update["task_status"] == {"cost": TaskStatus.SUCCEEDED}


def test_a_registered_tool_the_task_does_not_list_is_refused() -> None:
    update, model = attempt(
        call("date_calculator", start="2026-12-19", days=1), done(), tools=default_tools()
    )

    [refused] = [event for event in update["trace"] if event.event == "tool_failed"]
    assert refused.detail["tool"] == "date_calculator"
    assert refused.detail["reason"] == "not_allowed"
    assert "date_calculator" not in model.calls[0].messages[-1].content
    assert update["task_status"] == {"cost": TaskStatus.SUCCEEDED}


def test_timeline_names_a_refused_tool_call() -> None:
    update, _ = attempt(call("echo", text="hi"), done())
    state: Any = {"objective": "o", "trace": update["trace"]}

    timeline = render_timeline(state)
    assert "cost attempt 1 tool call echo REFUSED (not_allowed)" in timeline
    assert "reported back to the model" in timeline


@pytest.mark.parametrize("value", [0, 21])
def test_max_tool_calls_setting_is_bounded(value: int) -> None:
    assert OrchestratorSettings(_env_file=None).max_tool_calls == 5
    with pytest.raises(ValidationError, match="max_tool_calls"):
        OrchestratorSettings(_env_file=None, max_tool_calls=value)
