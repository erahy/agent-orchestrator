"""Command line: ``python -m orchestrator run "<objective>"``.

Runs an objective on the model configured by ``ORCH_MODEL_*``, prints the timeline and the final
report, and optionally writes a run trace. The model server is checked before anything else, so a
wrong URL or key is one line on stderr instead of a run full of failed calls.
"""

import argparse
import asyncio
import io
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final, TextIO

import httpx
from pydantic import ValidationError

from orchestrator.config import OrchestratorSettings
from orchestrator.graph import GraphRun, build_graph, run_objective
from orchestrator.providers import OpenAICompatibleModel, ProviderError
from orchestrator.schema import RunOutcome
from orchestrator.timeline import render_timeline
from orchestrator.tracing.export import write_run_trace

EXIT_COMPLETE: Final = 0
EXIT_INCOMPLETE: Final = 1
"""The run ended with a partial or failed outcome, hit its step limit, or lost its trace file."""
EXIT_NOT_STARTED: Final = 2
"""Nothing ran: bad arguments or settings, or the model server is not usable."""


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
            "partial, failed or stopped run, 2 nothing was run (arguments, settings, server)."
        ),
    )
    run.add_argument("objective", help="What the agents should achieve, in plain language.")
    run.add_argument(
        "--trace-out", type=Path, metavar="PATH", help="also write the run to PATH as JSON"
    )
    run.add_argument(
        "-v", "--verbose", action="store_true", help="log every agent decision to stderr"
    )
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
    logging.basicConfig(stream=err, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("orchestrator").setLevel(logging.INFO if args.verbose else logging.WARNING)
    return _run(args.objective, args.trace_out, out, err, transport)


def _run(
    objective: str,
    trace_out: Path | None,
    out: TextIO,
    err: TextIO,
    transport: httpx.AsyncBaseTransport | None,
) -> int:
    def refuse(message: str) -> int:
        print(f"error: {message}", file=err)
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
    try:
        run = asyncio.run(_check_and_run(objective, model, settings, err))
    except ProviderError as error:
        return refuse(
            f"the model server at {settings.model_base_url} is not usable: {error}. Start it "
            "(for example Ollama) or check ORCH_MODEL_BASE_URL and ORCH_MODEL_API_KEY."
        )
    return _report(run, settings, trace_out, out, err)


async def _check_and_run(
    objective: str, model: OpenAICompatibleModel, settings: OrchestratorSettings, err: TextIO
) -> GraphRun:
    """Raises :class:`ProviderError` only from the check; during the run, nodes record them."""
    available = await model.list_models()
    if available is not None and model.name not in available:
        # Only a warning: servers accept names they do not list (aliases, Ollama's ":latest").
        print(
            f"warning: the server does not list model {model.name!r}; "
            f"it lists: {', '.join(available) or 'none'}",
            file=err,
        )
    return await run_objective(build_graph(model, settings), objective, settings)


def _report(
    run: GraphRun,
    settings: OrchestratorSettings,
    trace_out: Path | None,
    out: TextIO,
    err: TextIO,
) -> int:
    print(render_timeline(run.state), file=out)
    report = run.state.get("final_report")
    complete = report is not None and report.outcome is RunOutcome.COMPLETE
    if not run.finished:
        print(
            f"error: the run was stopped after {settings.max_graph_steps} graph steps "
            "(ORCH_MAX_GRAPH_STEPS) before it could write a final report",
            file=err,
        )
    if trace_out is not None:
        try:
            write_run_trace(run.state, trace_out)
        except OSError as error:
            print(f"error: could not write the run trace: {error}", file=err)
            return EXIT_INCOMPLETE
        print(f"\nRun trace written to {trace_out}", file=out)
    return EXIT_COMPLETE if complete else EXIT_INCOMPLETE
