"""Run trace export: everything a run left in the graph state, as one JSON file.

:func:`build_run_trace` copies a final :class:`OrchestratorState` into a :class:`RunTrace`,
:func:`write_run_trace` writes it and :func:`load_run_trace` reads it back, so
``load_run_trace(path) == build_run_trace(state)`` after ``write_run_trace(state, path)``.
:func:`restore_state` turns a loaded trace back into a state, for code that reads states, such as
:func:`orchestrator.timeline.render_timeline`.

The file is UTF-8 JSON with sorted keys, two-space indentation and ``\\n`` line endings. It holds
what the state holds and why the run stopped early, if it did: no file paths, host names, settings
or environment variables.
Timestamps are the ones the nodes recorded, so two runs of the same plan give files that differ
only in their ``run_id`` and ``timestamp`` values (and in ``elapsed_ms`` trace details). See
docs/adr/0007-run-trace-export-and-graph-doc.md.
"""

import json
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from orchestrator.schema import (
    FinalReport,
    JudgeVerdict,
    NonEmptyStr,
    Plan,
    PlannerFailure,
    Reassignment,
    ReviewFailure,
    StopReason,
    TaskFailure,
    TaskId,
    TaskStatus,
    TraceEvent,
    WorkerResult,
)
from orchestrator.state import OrchestratorState

SCHEMA_VERSION: Final = 4
"""Version of the ``run.json`` layout. Raise it whenever a field is added, removed or changes
meaning; :func:`load_run_trace` refuses every other version."""


class RunTraceError(Exception):
    """A run trace file could not be read as a :class:`RunTrace`."""


class MalformedRunTraceError(RunTraceError):
    """The file is not UTF-8 JSON, or its content does not match the :class:`RunTrace` schema."""


class UnsupportedRunTraceVersionError(RunTraceError):
    """The file declares a ``schema_version`` this code does not read."""

    def __init__(self, path: Path, found: object) -> None:
        self.path = path
        self.found = found
        super().__init__(
            f"{path.name}: unsupported run trace schema_version {found!r} "
            f"(this version reads {SCHEMA_VERSION})"
        )


class RunTrace(BaseModel):
    """One run, finished or stopped early.

    Except for ``schema_version`` and ``stopped``, field names and meanings are those of
    :class:`OrchestratorState`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[4] = SCHEMA_VERSION
    run_id: NonEmptyStr | None = None
    """Matches the ``run_id`` of the run's log lines; ``None`` for a graph invoked directly."""
    objective: NonEmptyStr
    plan: Plan | None = None
    """The plan as it stood at the end of the run (replacement tasks included); ``None`` when
    planning failed."""
    task_status: dict[TaskId, TaskStatus] = Field(default_factory=dict)
    results: dict[TaskId, WorkerResult] = Field(default_factory=dict)
    """The latest result of each task that produced one."""
    task_failures: tuple[TaskFailure, ...] = ()
    planner_failures: tuple[PlannerFailure, ...] = ()
    verdicts: dict[TaskId, JudgeVerdict] = Field(default_factory=dict)
    """The judge's verdict on the latest reviewed attempt of each task; earlier rejections are in
    ``trace`` as ``result_rejected`` events."""
    review_failures: tuple[ReviewFailure, ...] = ()
    reassignments: tuple[Reassignment, ...] = ()
    trace: tuple[TraceEvent, ...] = ()
    """Every trace event in the order the state holds them. Events of workers that ran in the
    same step have no meaningful order between them."""
    final_report: FinalReport | None = None
    stopped: StopReason | None = None
    """Why the run ended early; ``None`` when the graph ran to its end. Tasks still ``running`` in
    ``task_status`` were in progress at that moment."""


def build_run_trace(state: OrchestratorState, *, stopped: StopReason | None = None) -> RunTrace:
    """Copy a graph state into a :class:`RunTrace`; keys the run never wrote are empty.

    ``stopped`` is :attr:`GraphRun.stopped <orchestrator.graph.GraphRun.stopped>`: the state
    cannot hold it, because no node runs after a run has been stopped.
    """
    return RunTrace(
        run_id=state.get("run_id"),
        objective=state["objective"],
        plan=state.get("plan"),
        task_status=dict(state.get("task_status", {})),
        results=dict(state.get("results", {})),
        task_failures=tuple(state.get("task_failures", ())),
        planner_failures=tuple(state.get("planner_failures", ())),
        verdicts=dict(state.get("verdicts", {})),
        review_failures=tuple(state.get("review_failures", ())),
        reassignments=tuple(state.get("reassignments", ())),
        trace=tuple(state.get("trace", ())),
        final_report=state.get("final_report"),
        stopped=stopped,
    )


def restore_state(run_trace: RunTrace) -> OrchestratorState:
    """The graph state ``run_trace`` was built from: the inverse of :func:`build_run_trace`.

    Keys the run never wrote come back empty instead of missing, and ``stopped`` is not part of
    the state. For reading only: the state does not say which node was to run next, so a run cannot
    be continued from it.
    """
    state = OrchestratorState(
        objective=run_trace.objective,
        plan=run_trace.plan,
        task_status=dict(run_trace.task_status),
        results=dict(run_trace.results),
        task_failures=list(run_trace.task_failures),
        planner_failures=list(run_trace.planner_failures),
        verdicts=dict(run_trace.verdicts),
        review_failures=list(run_trace.review_failures),
        reassignments=list(run_trace.reassignments),
        trace=list(run_trace.trace),
        final_report=run_trace.final_report,
    )
    if run_trace.run_id is not None:
        state["run_id"] = run_trace.run_id
    return state


def dump_run_trace(run_trace: RunTrace) -> str:
    """The file content for ``run_trace``: JSON with sorted keys, ending in a newline."""
    document = run_trace.model_dump(mode="json")
    return json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_run_trace(
    state: OrchestratorState, path: Path, *, stopped: StopReason | None = None
) -> RunTrace:
    """Write the run in ``state`` to ``path`` (created or overwritten, parent directories
    created) and return what was written."""
    run_trace = build_run_trace(state, stopped=stopped)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump_run_trace(run_trace), encoding="utf-8", newline="\n")
    return run_trace


def load_run_trace(path: Path) -> RunTrace:
    """Read a file written by :func:`write_run_trace`.

    Raises:
        MalformedRunTraceError: the file is not UTF-8 JSON holding an object, or the object does
            not validate as a :class:`RunTrace`.
        UnsupportedRunTraceVersionError: ``schema_version`` is missing or is not
            :data:`SCHEMA_VERSION`. Checked before anything else in the object.
        OSError: the file cannot be read (for example it does not exist).
    """
    try:
        document = json.loads(path.read_bytes().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise MalformedRunTraceError(f"{path.name}: not UTF-8 JSON: {error}") from error
    if not isinstance(document, dict):
        raise MalformedRunTraceError(
            f"{path.name}: expected a JSON object, got {type(document).__name__}"
        )
    version = document.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        raise UnsupportedRunTraceVersionError(path, version)
    try:
        return RunTrace.model_validate(document)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in issue['loc'])}: {issue['msg']}"
            for issue in error.errors()
        )
        raise MalformedRunTraceError(f"{path.name}: not a valid run trace: {problems}") from error
