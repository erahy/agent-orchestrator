"""Plain-text view of a run: its plan, a timeline built from the trace, and its final report.

Used by the failure demo (:mod:`orchestrator.demo`) and by ``python -m orchestrator run``, which
also shows one :func:`render_step` line per graph step while the run is in progress.
"""

import json
import textwrap
from collections.abc import Sequence
from typing import Final

from pydantic import JsonValue

from orchestrator.judge.judge import NODE_NAME as JUDGE_NODE
from orchestrator.schema import FailureKind, FinalReport, TaskStatus, TraceEvent, Verdict
from orchestrator.state import OrchestratorState
from orchestrator.workers.worker import NODE_NAME as WORKER_NODE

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


def render_step(state: OrchestratorState, events: Sequence[TraceEvent]) -> str | None:
    """One line on the step that just added ``events`` and led to ``state``.

    ``None`` for a step that recorded nothing, such as a judge pass after every worker failed.
    Names and counts only: the reasons are in the timeline printed at the end.
    """
    if not events:
        return None
    tasks: dict[str, list[str]] = {}
    for event in ordered_trace({**state, "trace": list(events)}):
        tasks.setdefault(event.event, []).append(event.task_id or "")
    parts = [
        f"{text} {', '.join(tasks[name])}"
        for name, text in (
            ("attempt_succeeded", "finished"),
            ("attempt_failed", "failed"),
            ("result_rejected", "sent back"),
            ("review_failed", "could not review"),
            ("task_abandoned", "gave up on"),
            ("task_reassigned", "replaced"),
            ("reassignment_failed", "could not replace"),
            ("task_dispatched", "started"),
        )
        if name in tasks
    ]
    plan = state.get("plan")
    if "plan_accepted" in tasks and plan is not None:
        parts.append(f"{len(plan.tasks)} task(s) planned")
    if "planning_failed" in tasks:
        parts.append("no usable plan")
    if events[0].node == JUDGE_NODE:
        parts.append(_accepted_so_far(state))
    if "run_finished" in tasks:
        parts.append("nothing left to run")
    report = state.get("final_report")
    if "run_synthesized" in tasks and report is not None:
        parts.append(f"final report built, outcome {report.outcome.value}")
    return f"{events[0].node}: {'; '.join(parts)}"


def _accepted_so_far(state: OrchestratorState) -> str:
    """Accepted results out of the tasks still wanted; a replaced task counts once."""
    plan = state.get("plan")
    replaced = {r.abandoned_id for r in state.get("reassignments", ()) if r.accepted}
    wanted = {task.id for task in plan.tasks} - replaced if plan is not None else set()
    accepted = [
        task_id
        for task_id, verdict in state.get("verdicts", {}).items()
        if verdict.decision is Verdict.ACCEPT
    ]
    return f"{len(accepted)} of {len(wanted)} task(s) accepted so far"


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
        case "plan_rejected":
            return f"plan attempt {detail['attempt']} REJECTED ({detail['kind']})", [
                f"why: {detail['error_type']}: {detail.get('message', '')}"
            ]
        case "planning_failed":
            return f"planning FAILED after {detail['attempts']} attempt(s)", []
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
        case "tool_called":
            arguments = json.dumps(detail.get("arguments"), sort_keys=True, ensure_ascii=False)
            result = json.dumps(detail.get("result"), sort_keys=True, ensure_ascii=False)
            return f"{task_id} attempt {detail['attempt']} called {detail['tool']}", [
                f"arguments: {arguments}",
                f"result: {result}",
            ]
        case "tool_failed":
            outcome = "REFUSED" if detail.get("reason") == "not_allowed" else "FAILED"
            return (
                f"{task_id} attempt {detail['attempt']} tool call {detail['tool']} "
                f"{outcome} ({detail['reason']})",
                [f"why: {detail.get('message', '')}", "reported back to the model"],
            )
        case "result_accepted":
            return f"{task_id} attempt {detail['attempt']}: verdict accept", []
        case "result_rejected":
            return f"{task_id} attempt {detail['attempt']}: verdict {detail['decision']}", [
                f"- {reason}" for reason in _strings(detail.get("reasons"))
            ]
        case "review_attempt_failed":
            return (
                f"{task_id} attempt {detail['attempt']}: review attempt "
                f"{detail['review_attempt']} FAILED ({detail['kind']}), asking again",
                [f"why: {detail['error_type']}: {detail.get('message', '')}"],
            )
        case "review_failed":
            return (
                f"{task_id} attempt {detail['attempt']}: review FAILED ({detail['kind']}) "
                f"after {detail['review_attempt']} attempt(s)",
                [
                    f"why: {detail['error_type']}: {detail.get('message', '')}",
                    "result kept but unreviewed; it is left out of the answer",
                ],
            )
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
        case "reassignment_attempt_failed":
            return (
                f"{task_id}: replacement attempt {detail['planner_attempt']} FAILED, asking again",
                [f"why: {detail['failure']}"],
            )
        case "reassignment_failed":
            asked = detail.get("planner_attempt")
            after = f" after {asked} attempt(s)" if asked is not None else ""
            return f"{task_id}: reassignment FAILED{after}", [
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
        case "synthesis_failed":
            return f"synthesis attempt {detail['attempt']} FAILED ({detail['kind']})", [
                f"why: {detail['error_type']}: {detail.get('message', '')}"
            ]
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
