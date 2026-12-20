"""Progress lines of a run, on the scripted failure demo and a run without a plan."""

import asyncio

from orchestrator import demo
from orchestrator.graph import OrchestratorGraph, build_graph, run_objective
from orchestrator.providers import ScriptedModel
from orchestrator.state import OrchestratorState
from orchestrator.timeline import render_step


def step_lines(graph: OrchestratorGraph) -> list[str | None]:
    states: list[OrchestratorState] = []
    asyncio.run(run_objective(graph, "x", demo.demo_settings(), on_step=states.append))
    seen = [len(state.get("trace", [])) for state in states]
    return [
        render_step(after, after.get("trace", [])[count:])
        for count, after in zip(seen, states[1:], strict=False)
    ]


def test_every_kind_of_recovery_has_a_line() -> None:
    assert step_lines(demo.demo_graph(demo.demo_settings())) == [
        "planner: 5 task(s) planned",
        "scheduler: started sources, prices, figures",
        "worker: failed sources, prices, figures",
        None,  # The judge had nothing to review.
        "scheduler: started sources, prices, figures",
        "worker: finished sources, figures; failed prices",
        "judge: sent back figures; 1 of 5 task(s) accepted so far",
        "scheduler: started prices, figures",
        "worker: finished figures; failed prices",
        "judge: 2 of 5 task(s) accepted so far",
        "scheduler: gave up on prices",
        "reassign: replaced prices",
        "scheduler: started quotes, budget",
        "worker: finished quotes, budget",
        "judge: 4 of 5 task(s) accepted so far",
        "scheduler: started compare",
        "worker: finished compare",
        "judge: 5 of 5 task(s) accepted so far",
        "scheduler: nothing left to run",
        "synthesizer: final report built, outcome complete",
    ]


def test_a_run_without_a_plan_says_so() -> None:
    graph = build_graph(ScriptedModel([{}], name="planner"), demo.demo_settings())
    assert step_lines(graph) == [
        "planner: no usable plan",
        None,
        "synthesizer: final report built, outcome failed",
    ]
