"""Deterministic failure demo: ``python -m orchestrator.demo [--scenario NAME]``.

Every model here is a :class:`ScriptedModel` (deterministic replay, not an LLM) and nothing goes
over the network. The graph gets the built-in tool registry
(:func:`orchestrator.tools.default_tools`, offline tools only), so the planner may only
name registered tools. The scenarios are in :mod:`orchestrator.demo_scenarios`:

- ``recovery`` (the default): every failure is recovered from and the run ends ``complete``;
- ``unrecovered``: a task and its replacement both fail, and the run ends ``partial`` with the
  unresolved issues listed.

:func:`run_demo` returns the final graph state and :func:`main` prints it as plain text
(:func:`orchestrator.timeline.render_timeline`). ``--trace-out PATH`` also writes the
run to ``PATH`` as JSON (:mod:`orchestrator.tracing.export`).
"""

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final, cast

from orchestrator.config import OrchestratorSettings
from orchestrator.demo_scenarios import RECOVERY, SCENARIOS, DemoScenario
from orchestrator.graph import OrchestratorGraph, build_graph, run_config
from orchestrator.providers import ScriptedModel
from orchestrator.state import OrchestratorState
from orchestrator.timeline import render_timeline
from orchestrator.tools import default_tools
from orchestrator.tracing.export import write_run_trace
from orchestrator.workers import task_script_key

WORKER_TIMEOUT_SECONDS: Final = 0.2


def demo_settings(
    scenario: DemoScenario = RECOVERY, *, worker_timeout_seconds: float = WORKER_TIMEOUT_SECONDS
) -> OrchestratorSettings:
    """Settings for the demo, every field explicit so ``ORCH_*`` variables and ``.env`` are
    ignored."""
    return OrchestratorSettings(
        _env_file=None,
        max_task_retries=2,
        max_graph_steps=50,
        worker_timeout_seconds=worker_timeout_seconds,
        judge_timeout_seconds=1.0,
        synthesizer_timeout_seconds=1.0,
        planner_timeout_seconds=1.0,
        planner_max_attempts=scenario.planner_max_attempts,
        max_reassignments=1,
        model_provider="scripted",
    )


def demo_graph(
    settings: OrchestratorSettings, scenario: DemoScenario = RECOVERY
) -> OrchestratorGraph:
    """The graph with fresh scripts; they are used up by one run."""
    return build_graph(
        ScriptedModel(scenario.planner, name="planner"),
        settings,
        worker_model=ScriptedModel.keyed(scenario.workers, key=task_script_key, name="workers"),
        judge_model=ScriptedModel.keyed(scenario.judge, key=task_script_key, name="judge"),
        synthesizer_model=ScriptedModel([scenario.synthesis], name="synthesizer"),
        tools=default_tools(),
    )


async def run_demo(
    scenario: DemoScenario = RECOVERY, *, worker_timeout_seconds: float = WORKER_TIMEOUT_SECONDS
) -> OrchestratorState:
    """Run one scenario and return the final graph state."""
    settings = demo_settings(scenario, worker_timeout_seconds=worker_timeout_seconds)
    final = await demo_graph(settings, scenario).ainvoke(
        {"objective": scenario.objective}, config=run_config(settings)
    )
    return cast(OrchestratorState, final)


def main(argv: Sequence[str] | None = None) -> int:
    """Run a scenario and print its timeline; exit code 0 when the run produced a final report,
    also a ``partial`` one: ``unrecovered`` is meant to end that way.

    ``argv`` defaults to the command line. With ``--trace-out PATH`` the run is also written to
    ``PATH`` as a run trace and one more line names the file.
    """
    parser = argparse.ArgumentParser(
        prog="python -m orchestrator.demo",
        description="Run the deterministic failure demo and print its timeline.",
    )
    parser.add_argument(
        "--scenario",
        choices=tuple(SCENARIOS),
        default=RECOVERY.name,
        help="recovery: every failure is recovered from, the run ends complete (default); "
        "unrecovered: a task and its replacement fail, the run ends partial",
    )
    parser.add_argument(
        "--trace-out",
        type=Path,
        metavar="PATH",
        help="also write the run (plan, statuses, results, failures, verdicts, trace events, "
        "final report) to PATH as JSON",
    )
    args = parser.parse_args(argv)
    trace_out: Path | None = args.trace_out
    # The timeline already shows every failure; keep the nodes' warnings off stderr.
    logging.getLogger("orchestrator").addHandler(logging.NullHandler())
    state = asyncio.run(run_demo(SCENARIOS[args.scenario]))
    print(render_timeline(state))
    if trace_out is not None:
        write_run_trace(state, trace_out)
        print()
        print(f"Run trace written to {trace_out}")
    return 0 if state.get("final_report") is not None else 1


if __name__ == "__main__":
    sys.exit(main())
