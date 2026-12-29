"""Command line: ``python -m orchestrator run "<objective>"`` and ``show RUN.json``.

``run`` runs an objective on the model configured by ``ORCH_MODEL_*``, prints the timeline and the
final report, and optionally writes a run trace. The model server is checked before anything else,
so a wrong URL or key is one line on stderr instead of a run full of failed calls.

``show`` prints a run trace written with ``--trace-out`` as the same timeline and final report. It
needs no settings and no model.
"""

import argparse
import asyncio
import contextlib
import io
import logging
import signal
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Final, TextIO

import httpx
from pydantic import ValidationError

from orchestrator.config import OrchestratorSettings
from orchestrator.graph import GraphRun, build_graph, run_objective
from orchestrator.observability import LogFormat, logging_to
from orchestrator.providers import OpenAICompatibleModel, ProviderError
from orchestrator.schema import RunOutcome, StopReason
from orchestrator.state import OrchestratorState
from orchestrator.timeline import render_step, render_timeline
from orchestrator.tools import default_tools
from orchestrator.tracing.export import (
    RunTraceError,
    load_run_trace,
    restore_state,
    write_run_trace,
)

logger = logging.getLogger("orchestrator.cli")

type Report = Callable[[int, str], None]
"""Shows the user one warning or error, given its logging level."""

type OnStep = Callable[[OrchestratorState], None]

EXIT_COMPLETE: Final = 0
EXIT_INCOMPLETE: Final = 1
"""The run ended with a partial or failed outcome, hit its step limit, or lost its trace file."""
EXIT_NOT_STARTED: Final = 2
"""Nothing ran: bad arguments or settings, or the model server is not usable. ``show``: the file
is not a run trace this version reads."""
EXIT_INTERRUPTED: Final = 130
"""Ctrl+C, before or during the run. What the run had done by then is printed and traced."""
EXIT_TERMINATED: Final = 143
"""SIGTERM (``docker stop``, ``kill``) on POSIX; otherwise handled like Ctrl+C. 128 + 15."""


class _TerminatedError(Exception):
    """The run was cancelled because the process received SIGTERM."""


@contextlib.contextmanager
def _cancel_on_sigterm() -> Iterator[None]:
    """Turns SIGTERM into a cancellation of the running task, the way asyncio turns Ctrl+C into
    one, and raises :class:`_TerminatedError` instead of the resulting ``CancelledError``.

    Without it, SIGTERM ends the process at once, with no timeline and no trace. Windows does not
    deliver SIGTERM to an event loop (``add_signal_handler`` is not implemented there), so there
    the guard does nothing and the default behaviour stays.
    """
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    assert task is not None
    terminated = False

    def terminate() -> None:
        nonlocal terminated
        if not terminated:
            terminated = True
            task.cancel()

    try:
        loop.add_signal_handler(signal.SIGTERM, terminate)
    except (NotImplementedError, RuntimeError, ValueError):
        # Windows, or an event loop outside the main thread: no handler can be installed.
        yield
        return
    try:
        yield
    except asyncio.CancelledError:
        if not terminated:
            raise
        task.uncancel()
        raise _TerminatedError from None
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


class _Progress:
    """Prints one line per completed graph step, so that a slow run does not look stuck."""

    def __init__(self, err: TextIO) -> None:
        self._err = err
        self._step = 0
        self._events_seen = 0

    def __call__(self, state: OrchestratorState) -> None:
        events = state.get("trace", [])[self._events_seen :]
        # The first call brings the initial state, before any step.
        line = render_step(state, events) if self._step else "planning"
        if line is not None:
            print(f"step {self._step}: {line}" if self._step else line, file=self._err, flush=True)
        self._step += 1
        self._events_seen += len(events)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m orchestrator", description="Multi-agent orchestration on LangGraph."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "run",
        help="Plan and execute an objective with the configured model.",
        description=(
            "Runs OBJECTIVE on the OpenAI-compatible server set by ORCH_MODEL_* and prints the "
            "timeline and final report. Exit codes: 0 every task accepted and synthesized, 1 "
            "partial, failed or stopped run, 2 nothing was run (arguments, settings, server), 130 "
            "interrupted with Ctrl+C, 143 stopped by SIGTERM (for example docker stop)."
        ),
    )
    run.add_argument("objective", help="What the agents should achieve, in plain language.")
    run.add_argument(
        "--trace-out", type=Path, metavar="PATH", help="also write the run to PATH as JSON"
    )
    run.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="log every agent decision to stderr (default: one line per step on a terminal)",
    )
    run.add_argument(
        "--log-format",
        choices=["text", "json"],
        default="text",
        help="json writes everything on stderr as one JSON object per line (default: text)",
    )
    show = commands.add_parser(
        "show",
        help="Print a saved run trace as a timeline.",
        description=(
            "Prints the run in RUN.json, written by run --trace-out or by the demo, as the "
            "timeline and final report the run printed when it ended. Exit codes: 0 the run was "
            "shown, whatever its outcome, 2 the file cannot be read as a run trace."
        ),
    )
    show.add_argument("path", type=Path, metavar="RUN.json", help="A run trace file.")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    out: TextIO | None = None,
    err: TextIO | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    """Run the command line. ``transport`` replaces the network in tests."""
    args = _parser().parse_args(argv)
    out, err = out or sys.stdout, err or sys.stderr
    for stream in (out, err):
        # Model text can hold characters a Windows console or pipe encoding lacks; losing a
        # finished run to a UnicodeEncodeError would be worse than an escape sequence.
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="backslashreplace")
    if args.command == "show":
        return _show(args.path, out, err)
    log_format: LogFormat = args.log_format

    def report(level: int, message: str) -> None:
        if log_format == "json":
            logger.log(level, message)
        else:
            print(f"{logging.getLevelName(level).lower()}: {message}", file=err)

    # Progress is for someone watching; a redirected stderr keeps problems only.
    watched = err.isatty() and not args.verbose and log_format == "text"
    progress = _Progress(err) if watched else None
    level = logging.INFO if args.verbose else logging.WARNING
    with logging_to(err, log_format=log_format, level=level):
        return _run(args.objective, args.trace_out, out, report, transport, progress)


def _show(path: Path, out: TextIO, err: TextIO) -> int:
    try:
        run_trace = load_run_trace(path)
    except (RunTraceError, OSError) as error:
        print(f"error: cannot read the run trace: {error}", file=err)
        return EXIT_NOT_STARTED
    try:
        timeline = render_timeline(restore_state(run_trace))
    except (KeyError, ValueError) as error:
        # The schema leaves event details open, so an edited file can load and still lack some.
        print(
            f"error: {path.name}: a trace event has a missing or unknown detail: {error}", file=err
        )
        return EXIT_NOT_STARTED
    print(timeline, file=out)
    if run_trace.stopped is StopReason.INTERRUPTED:
        reason = "it was interrupted"
    elif run_trace.stopped is StopReason.STEP_LIMIT:
        reason = "it reached its limit of graph steps"
    else:
        return EXIT_COMPLETE
    print(f"note: this run did not finish: {reason}", file=err)
    return EXIT_COMPLETE


def _run(
    objective: str,
    trace_out: Path | None,
    out: TextIO,
    report: Report,
    transport: httpx.AsyncBaseTransport | None,
    progress: OnStep | None,
) -> int:
    def refuse(message: str) -> int:
        report(logging.ERROR, message)
        return EXIT_NOT_STARTED

    objective = objective.strip()
    if not objective:
        return refuse("the objective must not be empty")
    if trace_out is not None and trace_out.is_dir():
        return refuse(f"--trace-out {trace_out} is a directory")
    try:
        settings = OrchestratorSettings()
    except ValidationError as error:
        # str(error) would repeat the rejected values, which can include the API key.
        problems = "; ".join(
            f"{'.'.join(str(part) for part in issue['loc']) or 'settings'}: {issue['msg']}"
            for issue in error.errors()
        )
        return refuse(f"invalid ORCH_* settings: {problems}")
    if settings.model_provider != "openai_compatible":
        return refuse(
            "no model is configured: set ORCH_MODEL_PROVIDER=openai_compatible and "
            "ORCH_MODEL_NAME (python -m orchestrator.demo runs without a model)"
        )

    model = OpenAICompatibleModel.from_settings(settings, transport=transport)
    latest: OrchestratorState | None = None

    def keep(state: OrchestratorState) -> None:
        nonlocal latest
        latest = state
        if progress is not None:
            progress(state)

    terminated = False
    try:
        run = asyncio.run(_check_and_run(objective, model, settings, report, keep))
    except (KeyboardInterrupt, _TerminatedError) as error:
        terminated = isinstance(error, _TerminatedError)
        if latest is None:
            report(logging.ERROR, f"{_stopped_by(terminated)} before the run started")
            return _interrupted_exit(terminated)
        run = GraphRun(latest, stopped=StopReason.INTERRUPTED)
    except ProviderError as error:
        return refuse(
            f"the model server at {settings.model_base_url} is not usable: {error}. Start it "
            "(for example Ollama) or check ORCH_MODEL_BASE_URL and ORCH_MODEL_API_KEY."
        )
    return _finish(run, settings, trace_out, out, report, terminated=terminated)


def _stopped_by(terminated: bool) -> str:
    return "stopped by SIGTERM" if terminated else "interrupted"


def _interrupted_exit(terminated: bool) -> int:
    return EXIT_TERMINATED if terminated else EXIT_INTERRUPTED


async def _check_and_run(
    objective: str,
    model: OpenAICompatibleModel,
    settings: OrchestratorSettings,
    report: Report,
    on_step: OnStep,
) -> GraphRun:
    """Raises :class:`ProviderError` only from the check; during the run, nodes record them.

    The model's HTTP client is closed on every way out: success, a failure, a step limit, Ctrl+C,
    SIGTERM.
    """
    with _cancel_on_sigterm():
        return await _run_with(objective, model, settings, report, on_step)


async def _run_with(
    objective: str,
    model: OpenAICompatibleModel,
    settings: OrchestratorSettings,
    report: Report,
    on_step: OnStep,
) -> GraphRun:
    async with model:
        available = await model.list_models()
        if available is not None and model.name not in available:
            # Only a warning: servers accept names they do not list (aliases, Ollama's ":latest").
            report(
                logging.WARNING,
                f"the server does not list model {model.name!r}; "
                f"it lists: {', '.join(available) or 'none'}",
            )
        graph = build_graph(model, settings, tools=default_tools())
        return await run_objective(graph, objective, settings, on_step=on_step)


def _finish(
    run: GraphRun,
    settings: OrchestratorSettings,
    trace_out: Path | None,
    out: TextIO,
    report: Report,
    *,
    terminated: bool = False,
) -> int:
    print(render_timeline(run.state), file=out)
    final = run.state.get("final_report")
    complete = final is not None and final.outcome is RunOutcome.COMPLETE
    if run.stopped is StopReason.INTERRUPTED:
        report(
            logging.ERROR,
            f"the run was {_stopped_by(terminated)}; it is shown up to its last completed step",
        )
    elif run.stopped is StopReason.STEP_LIMIT:
        report(
            logging.ERROR,
            f"the run was stopped after {settings.max_graph_steps} graph steps "
            "(ORCH_MAX_GRAPH_STEPS) before it could write a final report",
        )
    if trace_out is not None:
        try:
            write_run_trace(run.state, trace_out, stopped=run.stopped)
        except OSError as error:
            report(logging.ERROR, f"could not write the run trace: {error}")
            complete = False
        else:
            print(f"\nRun trace written to {trace_out}", file=out)
    if run.stopped is StopReason.INTERRUPTED:
        return _interrupted_exit(terminated)
    return EXIT_COMPLETE if complete else EXIT_INCOMPLETE
