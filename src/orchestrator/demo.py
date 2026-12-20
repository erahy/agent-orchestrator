"""Deterministic failure demo: ``python -m orchestrator.demo``.

Every model here is a :class:`ScriptedModel` (deterministic replay, not an LLM) and nothing goes
over the network. The graph gets the built-in tool registry
(:func:`orchestrator.tools.default_tools`, offline tools only), so the planner may only
name registered tools. The five-task plan is scripted so that, in one run:

- ``sources`` raises an exception on attempt 1, succeeds on attempt 2 and is accepted;
- ``prices`` exceeds the per-attempt timeout on every attempt and is abandoned; the planner
  replaces it with ``quotes`` (installer quotes instead of the price feed), which succeeds and is
  accepted;
- ``figures`` returns schema-invalid output, then a result the judge asks to revise, then a
  revised result the judge accepts;
- ``budget`` reads the accepted ``figures`` result and runs as a tool loop: it first asks for a
  tool its task does not list (refused, ``not_allowed``, and reported back to the model), then
  calls the calculator, then returns output built on the calculator's result, which the judge
  accepts;
- ``compare`` depended on ``prices``; it is re-pointed to ``quotes`` and runs once that result is
  accepted.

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

from pydantic import JsonValue

from orchestrator.config import OrchestratorSettings
from orchestrator.graph import OrchestratorGraph, build_graph, run_config
from orchestrator.providers import Delayed, ScriptedModel, ScriptedResponse
from orchestrator.state import OrchestratorState
from orchestrator.timeline import render_timeline
from orchestrator.tools import default_tools
from orchestrator.tracing.export import write_run_trace
from orchestrator.workers import task_script_key

OBJECTIVE: Final = "Brief on residential heat-pump prices in Germany for 2026"

DEMO_PLAN: Final[dict[str, JsonValue]] = {
    "objective": OBJECTIVE,
    "tasks": [
        {
            "id": "sources",
            "title": "Collect sources",
            "instructions": "List recent public reports on German heat-pump prices.",
        },
        {
            "id": "prices",
            "title": "Fetch installer price data",
            "instructions": "Fetch current installed prices from the installer price feed.",
        },
        {
            "id": "figures",
            "title": "Extract key figures",
            "instructions": "Extract average installed price and subsidy rate from the reports.",
        },
        {
            "id": "budget",
            "title": "Compute the net price after subsidy",
            "instructions": (
                "Compute the average installed price after the subsidy from the extracted figures."
            ),
            "required_tools": ["calculator"],
            "depends_on": ["figures"],
        },
        {
            "id": "compare",
            "title": "Compare reports with the market",
            "instructions": "Compare the reported figures with current installer prices.",
            "depends_on": ["figures", "prices"],
        },
    ],
}

DEMO_REPLACEMENT: Final[dict[str, JsonValue]] = {
    "id": "quotes",
    "title": "Collect installer quotes",
    "instructions": (
        "Collect published 2026 installed-price quotes from installer websites instead of the "
        "price feed, and report their median."
    ),
}
"""The planner's reply when asked to replace the abandoned ``prices`` task."""

WORKER_TIMEOUT_SECONDS: Final = 0.2

_TOO_SLOW: Final = Delayed(5.0, {"summary": "price feed answered too late"})

WORKER_SCRIPTS: Final[dict[str, list[ScriptedResponse]]] = {
    "sources": [
        ConnectionError("search service reset the connection"),
        {
            "summary": "Found 2 reports on 2026 heat-pump prices",
            "data": {"reports": ["BWP market report 2026", "Federal subsidy statistics Q3"]},
        },
    ],
    "prices": [_TOO_SLOW, _TOO_SLOW, _TOO_SLOW],
    "figures": [
        {"figures": {"average_price": 27500}},
        {
            "summary": "Average installed price 27500, subsidy 50",
            "data": {"average_price": 27500, "subsidy": 50},
        },
        {
            "summary": "Average installed price EUR 27,500 (p. 12); subsidy rate 50% (p. 4)",
            "data": {
                "average_price_eur": 27500,
                "average_price_page": 12,
                "subsidy_rate_percent": 50,
                "subsidy_rate_page": 4,
            },
        },
    ],
    "budget": [
        {"tool_call": {"tool": "search", "arguments": {"query": "BEG heat-pump subsidy cap 2026"}}},
        {
            "tool_call": {
                "tool": "calculator",
                "arguments": {"expression": "27500 * (100 - 50) / 100"},
            }
        },
        {
            "output": {
                "summary": "Average installed price after the 50% subsidy: EUR 13,750",
                "data": {
                    "average_price_eur": 27500,
                    "subsidy_rate_percent": 50,
                    "net_price_eur": 13750,
                },
            }
        },
    ],
    "quotes": [
        {
            "summary": "12 installer quotes for 2026, median installed price EUR 29,000",
            "data": {"quotes": 12, "median_price_eur": 29000},
        }
    ],
    "compare": [
        {
            "summary": "Current quotes (median EUR 29,000) are 5.5% above the reported EUR 27,500",
            "data": {
                "reported_average_eur": 27500,
                "quoted_median_eur": 29000,
                "difference_percent": 5.5,
            },
        }
    ],
}

JUDGE_SCRIPTS: Final[dict[str, list[ScriptedResponse]]] = {
    "sources": [{"decision": "accept"}],
    "figures": [
        {
            "decision": "revise",
            "reasons": ["state units for every figure", "cite the page each figure comes from"],
        },
        {"decision": "accept"},
    ],
    "budget": [{"decision": "accept"}],
    "quotes": [{"decision": "accept"}],
    "compare": [{"decision": "accept"}],
}

SYNTHESIS: Final[dict[str, JsonValue]] = {
    "summary": (
        "Two 2026 reports put the average installed heat-pump price at EUR 27,500, with up to "
        "50% covered by the federal subsidy (EUR 13,750 after subsidy); current installer quotes "
        "are 5.5% higher (median EUR 29,000)."
    ),
    "contributions": [
        {"task_id": "sources", "used_for": "the reports the figures come from"},
        {"task_id": "figures", "used_for": "average price and subsidy rate"},
        {"task_id": "budget", "used_for": "price after subsidy"},
        {"task_id": "quotes", "used_for": "current market price"},
        {"task_id": "compare", "used_for": "reported versus quoted price"},
    ],
}


def demo_settings(
    *, worker_timeout_seconds: float = WORKER_TIMEOUT_SECONDS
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
        planner_max_attempts=1,
        max_reassignments=1,
        model_provider="scripted",
    )


def demo_graph(settings: OrchestratorSettings) -> OrchestratorGraph:
    """The graph with fresh scripts; they are used up by one run."""
    return build_graph(
        ScriptedModel([DEMO_PLAN, DEMO_REPLACEMENT], name="planner"),
        settings,
        worker_model=ScriptedModel.keyed(WORKER_SCRIPTS, key=task_script_key, name="workers"),
        judge_model=ScriptedModel.keyed(JUDGE_SCRIPTS, key=task_script_key, name="judge"),
        synthesizer_model=ScriptedModel([SYNTHESIS], name="synthesizer"),
        tools=default_tools(),
    )


async def run_demo(*, worker_timeout_seconds: float = WORKER_TIMEOUT_SECONDS) -> OrchestratorState:
    """Run the scripted five-task plan and return the final graph state."""
    settings = demo_settings(worker_timeout_seconds=worker_timeout_seconds)
    final = await demo_graph(settings).ainvoke(
        {"objective": OBJECTIVE}, config=run_config(settings)
    )
    return cast(OrchestratorState, final)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the demo and print its timeline; exit code 0 when the run produced a final report.

    ``argv`` defaults to the command line. With ``--trace-out PATH`` the run is also written to
    ``PATH`` as a run trace and one more line names the file.
    """
    parser = argparse.ArgumentParser(
        prog="python -m orchestrator.demo",
        description="Run the deterministic failure demo and print its timeline.",
    )
    parser.add_argument(
        "--trace-out",
        type=Path,
        metavar="PATH",
        help="also write the run (plan, statuses, results, failures, verdicts, trace events, "
        "final report) to PATH as JSON",
    )
    trace_out: Path | None = parser.parse_args(argv).trace_out
    # The timeline already shows every failure; keep the nodes' warnings off stderr.
    logging.getLogger("orchestrator").addHandler(logging.NullHandler())
    state = asyncio.run(run_demo())
    print(render_timeline(state))
    if trace_out is not None:
        write_run_trace(state, trace_out)
        print()
        print(f"Run trace written to {trace_out}")
    return 0 if state.get("final_report") is not None else 1


if __name__ == "__main__":
    sys.exit(main())
