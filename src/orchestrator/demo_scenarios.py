"""Scripts for the deterministic demo (:mod:`orchestrator.demo`): what every model replies.

The replies are fixed (:class:`~orchestrator.providers.ScriptedModel` replays them, no LLM); which
task is retried, abandoned, replaced or blocked is decided by the graph.

:data:`RECOVERY` ends ``complete``:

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

:data:`UNRECOVERED` ends ``partial``, because every bound is reached:

- ``figures`` succeeds and is accepted;
- ``prices`` times out on every attempt and is abandoned;
- the planner's first replacement names a tool that is not registered and is sent back; the
  corrected one, ``quotes``, is added to the plan;
- ``quotes`` raises an exception on attempt 1, and the judge rejects attempts 2 and 3, so it is
  abandoned too; the one replacement allowed for ``prices`` is spent, so nobody is asked again;
- ``compare`` never runs, because it waits on ``quotes``. The report uses ``figures`` alone and
  lists what is missing.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from pydantic import JsonValue

from orchestrator.providers import Delayed, ScriptedResponse


@dataclass(frozen=True)
class DemoScenario:
    """One scripted run: the replies of every model, in the order they are used."""

    name: str
    objective: str
    planner: Sequence[ScriptedResponse]
    """The plan, then one reply per request for a replacement task."""
    workers: Mapping[str, Sequence[ScriptedResponse]]
    """Replies per task id, one per model call."""
    judge: Mapping[str, Sequence[ScriptedResponse]]
    synthesis: ScriptedResponse
    planner_max_attempts: int = 1


_OBJECTIVE: Final = "Brief on residential heat-pump prices in Germany for 2026"

_RECOVERY_PLAN: Final[dict[str, JsonValue]] = {
    "objective": _OBJECTIVE,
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

_QUOTES_REPLACEMENT: Final[dict[str, JsonValue]] = {
    "id": "quotes",
    "title": "Collect installer quotes",
    "instructions": (
        "Collect published 2026 installed-price quotes from installer websites instead of the "
        "price feed, and report their median."
    ),
}
"""The planner's reply when asked to replace the abandoned ``prices`` task."""

_TOO_SLOW: Final = Delayed(5.0, {"summary": "price feed answered too late"})

_RECOVERY_WORKERS: Final[dict[str, list[ScriptedResponse]]] = {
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

_RECOVERY_JUDGE: Final[dict[str, list[ScriptedResponse]]] = {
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

_RECOVERY_SYNTHESIS: Final[dict[str, JsonValue]] = {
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

RECOVERY: Final = DemoScenario(
    name="recovery",
    objective=_OBJECTIVE,
    planner=[_RECOVERY_PLAN, _QUOTES_REPLACEMENT],
    workers=_RECOVERY_WORKERS,
    judge=_RECOVERY_JUDGE,
    synthesis=_RECOVERY_SYNTHESIS,
)

UNRECOVERED: Final = DemoScenario(
    name="unrecovered",
    objective=_OBJECTIVE,
    planner=[
        {
            "objective": _OBJECTIVE,
            "tasks": [
                {
                    "id": "figures",
                    "title": "Extract key figures",
                    "instructions": "Extract the average installed price from public reports.",
                },
                {
                    "id": "prices",
                    "title": "Fetch installer price data",
                    "instructions": "Fetch current installed prices from the installer price feed.",
                },
                {
                    "id": "compare",
                    "title": "Compare reports with the market",
                    "instructions": "Compare the reported figures with current installer prices.",
                    "depends_on": ["figures", "prices"],
                },
            ],
        },
        {**_QUOTES_REPLACEMENT, "required_tools": ["web_search"]},
        _QUOTES_REPLACEMENT,
    ],
    workers={
        "figures": [
            {
                "summary": "Average installed price EUR 27,500 (BWP market report 2026, p. 12)",
                "data": {"average_price_eur": 27500, "average_price_page": 12},
            }
        ],
        "prices": [_TOO_SLOW, _TOO_SLOW, _TOO_SLOW],
        "quotes": [
            ConnectionError("installer directory refused the connection"),
            {
                "summary": "3 installer quotes, median installed price EUR 24,000",
                "data": {"quotes": 3, "median_price_eur": 24000, "year": 2023},
            },
            {
                "summary": "1 installer quote for 2026, EUR 31,000",
                "data": {"quotes": 1, "median_price_eur": 31000, "year": 2026},
            },
        ],
    },
    judge={
        "figures": [{"decision": "accept"}],
        "quotes": [
            {"decision": "revise", "reasons": ["the quotes are from 2023, the task asks for 2026"]},
            {"decision": "revise", "reasons": ["one quote is not enough for a median"]},
        ],
    },
    synthesis={
        "summary": (
            "Public reports put the average installed heat-pump price in Germany at EUR 27,500. "
            "Current market prices could not be established."
        ),
        "contributions": [{"task_id": "figures", "used_for": "average installed price"}],
        "limitations": ["The reported average has not been compared with current quotes."],
    },
    planner_max_attempts=2,
)

SCENARIOS: Final[Mapping[str, DemoScenario]] = {s.name: s for s in (RECOVERY, UNRECOVERED)}
