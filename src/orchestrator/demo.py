"""Deterministic failure demo: ``python -m orchestrator.demo``.

Every model here is a :class:`ScriptedModel` (deterministic replay, not an LLM) and nothing goes
over the network. The four-task plan is scripted so that, in one run:

- ``sources`` raises an exception on attempt 1, succeeds on attempt 2 and is accepted;
- ``prices`` exceeds the per-attempt timeout on every attempt and is abandoned; the planner
  replaces it with ``quotes`` (installer quotes instead of the price feed), which succeeds and is
  accepted;
- ``figures`` returns schema-invalid output, then a result the judge asks to revise, then a
  revised result the judge accepts;
- ``compare`` depended on ``prices``; it is re-pointed to ``quotes`` and runs once that result is
  accepted.

:func:`run_demo` returns the final graph state, :func:`render_timeline` turns its trace and final
report into plain text, and :func:`main` prints that text. ``--trace-out PATH`` also writes the
run to ``PATH`` as JSON (:mod:`orchestrator.tracing.export`).
"""

import argparse
import asyncio
import json
import logging
import sys
import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import Final, cast

from pydantic import JsonValue

from orchestrator.config import OrchestratorSettings
from orchestrator.graph import build_graph, run_config
from orchestrator.providers import Delayed, ScriptedModel, ScriptedResponse
from orchestrator.schema import FailureKind, FinalReport, TaskStatus, TraceEvent
from orchestrator.state import OrchestratorState
from orchestrator.tracing.export import write_run_trace
from orchestrator.workers import task_script_key
from orchestrator.workers.worker import NODE_NAME as WORKER_NODE

OBJECTIVE: Final = "Brief on residential heat-pump prices in Germany for 2026"

DEMO_PLAN: Final[dict[str, JsonValue]] = {
    "objective": OBJECTIVE,
    "tasks": [
        {
            "id": "sources",
            "title": "Collect sources",
            "instructions": "List recent public reports on German heat-pump prices.",
            "required_tools": ["search"],
        },
        {
            "id": "prices",
            "title": "Fetch installer price data",
            "instructions": "Fetch current installed prices from the installer price feed.",
            "required_tools": ["price_feed"],
        },
        {
            "id": "figures",
            "title": "Extract key figures",
            "instructions": "Extract average installed price and subsidy rate from the reports.",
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
    "required_tools": ["search"],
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
    "quotes": [{"decision": "accept"}],
    "compare": [{"decision": "accept"}],
}

SYNTHESIS: Final[dict[str, JsonValue]] = {
    "summary": (
        "Two 2026 reports put the average installed heat-pump price at EUR 27,500, with up to "
        "50% covered by the federal subsidy; current installer quotes are 5.5% higher (median "
        "EUR 29,000)."
    ),
    "contributions": [
        {"task_id": "sources", "used_for": "the reports the figures come from"},
        {"task_id": "figures", "used_for": "average price and subsidy rate"},
        {"task_id": "quotes", "used_for": "current market price"},
        {"task_id": "compare", "used_for": "reported versus quoted price"},
    ],
}

_DETECTED_BY: Final = {
    FailureKind.EXCEPTION: "the worker caught the exception raised by the model call",
    FailureKind.TIMEOUT: "the per-attempt deadline expired and the worker cancelled the call",
    FailureKind.INVALID_OUTPUT: "the response did not validate against the WorkerOutput schema",
}

_STATUS_AFTER: Final = {
    "task_dispatched": TaskStatus.RUNNING,
    "attempt_succeeded": TaskStatus.SUCCEEDED,
    "attempt_failed": TaskStatus.FAILED,
    "task_retry_scheduled": TaskStatus.RETRYING,
    "task_abandoned": TaskStatus.ABANDONED,
}

_NEW_STEP_NODES: Final = frozenset({"planner", "scheduler", "reassign", "synthesizer"})

_WIDTH: Final = 100
_NODE_COLUMN: Final = 12
_INDENT: Final = " " * (_NODE_COLUMN + 2)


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
        planner_max_attempts=1,
        max_reassignments=1,
        model_provider="scripted",
    )


async def run_demo(*, worker_timeout_seconds: float = WORKER_TIMEOUT_SECONDS) -> OrchestratorState:
    """Run the scripted four-task plan and return the final graph state."""
    settings = demo_settings(worker_timeout_seconds=worker_timeout_seconds)
    graph = build_graph(
        ScriptedModel([DEMO_PLAN, DEMO_REPLACEMENT], name="planner"),
        settings,
        worker_model=ScriptedModel.keyed(WORKER_SCRIPTS, key=task_script_key, name="workers"),
        judge_model=ScriptedModel.keyed(JUDGE_SCRIPTS, key=task_script_key, name="judge"),
        synthesizer_model=ScriptedModel([SYNTHESIS], name="synthesizer"),
    )
    final = await graph.ainvoke({"objective": OBJECTIVE}, config=run_config(settings))
    return cast(OrchestratorState, final)


def ordered_trace(state: OrchestratorState) -> list[TraceEvent]:
    """The trace with each run of consecutive worker events in plan order.

    Events of parallel workers have no meaningful order between them (ADR 0001); sorting each run
    by task makes the timeline independent of how their writes were merged.
    """
    plan = state.get("plan")
    position = {task.id: index for index, task in enumerate(plan.tasks)} if plan else {}
    ordered: list[TraceEvent] = []
    block: list[TraceEvent] = []
    for event in state.get("trace", ()):
        if block and event.node != block[0].node:
            ordered.extend(_by_task(block, position))
            block = []
        block.append(event)
    ordered.extend(_by_task(block, position))
    return ordered


def render_timeline(state: OrchestratorState) -> str:
    """Plain-text timeline of the run's trace followed by its final report.

    Only data that is the same on every run is shown (no timestamps or elapsed times).
    """
    plan = state.get("plan")
    replaces = {
        r.replacement_id: r.abandoned_id
        for r in state.get("reassignments", ())
        if r.replacement_id is not None
    }
    lines = [f"Objective: {state['objective']}", ""]
    if plan is not None:
        lines.append("Plan (as it stood at the end of the run)")
        for task in plan.tasks:
            notes = [f"depends on {', '.join(task.depends_on)}"] if task.depends_on else []
            if task.id in replaces:
                notes.append(f"replaces {replaces[task.id]}")
            after = f"  ({'; '.join(notes)})" if notes else ""
            lines.append(f"  {task.id:<10}{task.title}{after}")
        lines.append("")

    lines.append("Timeline")
    statuses: dict[str, TaskStatus] = {}
    replaced: dict[str, str] = {}
    previous_node = ""
    for event in ordered_trace(state):
        text, details = _describe(event, statuses, replaced)
        if text is None:
            continue
        task_id = event.task_id
        new_status = _STATUS_AFTER.get(event.event)
        if task_id is not None and new_status is not None:
            old_status = statuses.get(task_id, TaskStatus.PENDING)
            text += f"  [{old_status.value} -> {new_status.value}]"
            statuses[task_id] = new_status
        if previous_node and event.node != previous_node and event.node in _NEW_STEP_NODES:
            lines.append("")
        previous_node = event.node
        lines.append(_wrap(f"  {event.node:<{_NODE_COLUMN}}{text}", _INDENT))
        lines.extend(_wrap(_INDENT + detail, _INDENT + "  ") for detail in details)

    report = state.get("final_report")
    lines.append("")
    lines.extend(_render_report(report) if report is not None else ["No final report."])
    return "\n".join(lines)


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


def _by_task(block: list[TraceEvent], position: dict[str, int]) -> list[TraceEvent]:
    if not block or block[0].node != WORKER_NODE:
        return block
    return sorted(block, key=lambda e: position.get(e.task_id or "", len(position)))


def _describe(
    event: TraceEvent, statuses: dict[str, TaskStatus], replaced: dict[str, str]
) -> tuple[str | None, list[str]]:
    """One-line description of an event and its indented detail lines; ``None`` to skip it.

    ``statuses`` and ``replaced`` (abandoned task -> replacement) are updated as events are seen.
    """
    detail, task_id = event.detail, event.task_id
    match event.event:
        case "planning_started":
            return None, []
        case "plan_accepted":
            statuses.update(dict.fromkeys(_strings(detail.get("task_ids")), TaskStatus.PENDING))
            tasks = _listing(detail.get("task_ids"))
            return f"plan accepted on attempt {detail['attempt']}: {tasks}", []
        case "task_dispatched":
            return f"dispatch {task_id} attempt {detail['attempt']}", []
        case "attempt_started":
            feedback = _strings(detail.get("feedback"))
            if not feedback:
                return None, []
            return f"{task_id} attempt {detail['attempt']} started with the judge's feedback", [
                f"- {point}" for point in feedback
            ]
        case "attempt_succeeded":
            return f"{task_id} attempt {detail['attempt']} returned a valid result", []
        case "attempt_failed":
            kind = FailureKind(str(detail["kind"]))
            return f"{task_id} attempt {detail['attempt']} FAILED ({kind.value})", [
                f"why: {detail['error_type']}: {detail.get('message', '')}",
                f"detected: {_DETECTED_BY[kind]}",
            ]
        case "result_accepted":
            return f"{task_id} attempt {detail['attempt']}: verdict accept", []
        case "result_rejected":
            return f"{task_id} attempt {detail['attempt']}: verdict {detail['decision']}", [
                f"- {reason}" for reason in _strings(detail.get("reasons"))
            ]
        case "review_failed":
            return f"{task_id} attempt {detail['attempt']}: review FAILED ({detail['kind']})", [
                f"why: {detail['error_type']}: {detail.get('message', '')}",
                "result kept but unreviewed; it is left out of the answer",
            ]
        case "task_retry_scheduled":
            return f"{task_id}: retry as attempt {detail['next_attempt']}", [
                f"because: {_cause(detail)}"
            ]
        case "task_abandoned":
            return f"{task_id}: ABANDONED, {detail['reason']}", [f"last cause: {_cause(detail)}"]
        case "task_reassigned":
            replacement = str(detail["replacement"])
            statuses[replacement] = TaskStatus.PENDING
            replaced[str(task_id)] = replacement
            after = _listing(detail.get("depends_on"))
            return f"{task_id}: REASSIGNED to new task {replacement}  [{replacement}: pending]", [
                f"because: {detail['reason']}",
                f"new task: {detail['title']} (depends on {after})",
                f"re-pointed to {replacement}: {_listing(detail.get('repointed'))}",
            ]
        case "reassignment_failed":
            return f"{task_id}: reassignment FAILED", [
                f"why: {detail['failure']}",
                "the task stays abandoned; tasks that depend on it stay blocked",
            ]
        case "run_finished":
            blocked = detail.get("blocked")
            abandoned = [
                f"{task} (reassigned to {replaced[task]})" if task in replaced else task
                for task in _strings(detail.get("abandoned"))
            ]
            details = [
                f"succeeded: {_listing(detail.get('succeeded'))}",
                f"abandoned: {', '.join(abandoned) or 'none'}",
            ]
            details.extend(
                f"blocked: {task} (waits on abandoned {', '.join(_strings(on))})"
                for task, on in (blocked.items() if isinstance(blocked, dict) else ())
            )
            return "nothing left to dispatch, run finished", details
        case "run_synthesized":
            return (
                f"final report built: outcome {detail['outcome']}, "
                f"accepted {_listing(detail.get('accepted'))}",
                [],
            )
        case _:
            shown = {key: value for key, value in detail.items() if key != "elapsed_ms"}
            subject = f" {task_id}" if task_id else ""
            return f"{event.event}{subject} {json.dumps(shown, sort_keys=True)}", []


def _cause(detail: dict[str, JsonValue]) -> str:
    attempt = detail["failed_attempt"]
    if detail.get("cause") == "verdict":
        reasons = "; ".join(_strings(detail.get("reasons")))
        return f"the judge asked to {detail['decision']} attempt {attempt}: {reasons}"
    return f"attempt {attempt} failed ({detail['kind']}, {detail['error_type']})"


def _render_report(report: FinalReport) -> list[str]:
    lines = [
        "Final report",
        f"  outcome:  {report.outcome.value}",
        f"  accepted: {', '.join(report.accepted) or 'none'}",
        _wrap(f"  summary:  {report.summary or '(none)'}", "            "),
    ]
    if report.contributions:
        lines.append("  contributions:")
        lines.extend(f"    {c.task_id:<10}{c.used_for}" for c in report.contributions)
    if report.reassignments:
        lines.append("  reassignments:")
    for r in report.reassignments:
        outcome = f"replaced by {r.replacement_id}" if r.accepted else f"not replaced: {r.failure}"
        lines.append(_wrap(f"    {r.abandoned_id:<10}{outcome}", "      "))
        lines.append(_wrap(f"      after: {r.reason}", "        "))
    lines.append("  unresolved issues:" if report.unresolved else "  unresolved issues: none")
    for issue in report.unresolved:
        subject = f" [{issue.task_id}]" if issue.task_id else ""
        lines.append(_wrap(f"    {issue.kind.value}{subject}: {issue.detail}", "      "))
    return lines


def _strings(value: JsonValue | None) -> list[str]:
    return [str(item) for item in value] if isinstance(value, list) else []


def _listing(value: JsonValue | None) -> str:
    return ", ".join(_strings(value)) or "none"


def _wrap(text: str, indent: str) -> str:
    return textwrap.fill(
        text, width=_WIDTH, subsequent_indent=indent, break_on_hyphens=False, break_long_words=False
    )


if __name__ == "__main__":
    sys.exit(main())
