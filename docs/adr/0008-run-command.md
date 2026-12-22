# ADR 0008: A command that runs a real objective

- Status: accepted
- Date: 2026-12-15
- Amended: 2026-12-20 (section 6: Ctrl+C; section 7: progress), 2026-12-22 (section 8: SIGTERM)

## Context

The graph and the HTTP provider existed, but running an objective meant writing a Python script.
The only command was the failure demo, which is scripted. A real run differs from the demo in
three ways that matter to a command: the server may not be there, the run may take minutes and
cost money, and the text comes from a model rather than from this repository.

## Decisions

### 1. Check the server once, before the run

The nodes record provider errors as data, so a run against a server that is down does not crash:
it produces a failed report after every planner retry. That is right in the middle of a run and
useless at the start. `OpenAICompatibleModel.list_models()` sends one `GET /models` without
retries, and no connection, 401, 403, 429 or a 5xx stops the command with exit code 2. Any other
answer lets the run start: `/models` is not needed for chat completions, so a 404 proves only that
the server is up.

A configured model missing from the list is a warning, not an error. Servers accept names they do
not list (gateway aliases, Ollama's implicit `:latest`). If the name really is wrong, the planner
call fails with the server's own message, which the timeline now shows: `plan_rejected` events
carry the failure message, as `attempt_failed` already did.

### 2. Keep the state when the step limit stops a run

`graph.ainvoke` raises `GraphRecursionError` at `ORCH_MAX_GRAPH_STEPS` and the accepted results go
with it. `run_objective` follows the state values after each step instead and returns the last one
with `finished=False`. The command prints that timeline, writes the trace if asked, says which
setting stopped it and exits with 1. The synthesizer does not run in that case; reserving steps for
it would make the limit mean something else.

### 3. Exit codes

0 only when the outcome is `complete`; 1 for a partial, failed or stopped run, or when the trace
file could not be written; 2 when nothing was run. A partial report still contains an answer, but a
script should not mistake it for a full one.

### 4. Never lose a finished run to output

Model text can contain characters that a Windows console code page cannot encode. The command
switches its streams to `backslashreplace`, and an unwritable `--trace-out` is reported after the
timeline has been printed. Invalid settings are reported by field and message only, because
pydantic's default text repeats the rejected input, which can include the API key.

### 5. One renderer

`render_timeline` moved from `demo.py` to `orchestrator/timeline.py` unchanged apart from lines for
rejected plans, so the demo and real runs are read the same way.

### 6. Ctrl+C keeps the state too (2026-12-20)

An interrupted run is the case where the work done so far matters most: it was probably stopped
because it was slow or going wrong. The command prints the timeline, writes the trace and exits with
130, the shell convention for SIGINT. Interrupted during the server check, it exits with 130 and
writes nothing, because there is no run.

`run_objective` does not catch the cancellation. Returning a `GraphRun` from a cancelled coroutine
would break callers that cancel it on purpose (`asyncio.timeout`, a task group). It takes an `on_step`
callback instead, which hands out the state after each step, and the command keeps the last one.

The trace says why a run ended early: `stopped` is `step_limit` or `interrupted`. No node runs after a
run is stopped, so this cannot be part of the graph state; it is the one field of `RunTrace` besides
`schema_version` that does not mirror a state key (ADR 0007). The schema version is now 4.

Considered and rejected: following per-node updates so that a worker that finished inside an
interrupted step is kept. It would mean applying the state reducers outside LangGraph, and the saved
state would be one that no completed step of the graph ever had.

### 7. One progress line per step, on a terminal only (2026-12-20)

A local model can take minutes per step, and a silent command looks stuck. `run` prints one line per
completed step, built from the trace events that step added, through the same `on_step` callback as
section 6. The scheduler's line names the tasks it started, which is what the run is busy with until the
next line.

It goes to stderr, because stdout holds the result, and only when stderr is a terminal: in a pipe or a
CI log, stderr keeps its meaning of problems only. `--verbose` and `--log-format json` turn it off, since
both already report more. Failure reasons are left to the timeline.

LangGraph streams the input back before the first step. `run_objective` no longer passes that on as a
step, so the line numbers match `ORCH_MAX_GRAPH_STEPS`.

### 8. SIGTERM is handled like Ctrl+C, on POSIX (2026-12-22)

`docker stop` and most process managers send SIGTERM, whose default action ends the process with no
timeline and no trace: the same loss section 6 removed for Ctrl+C. While the run's event loop is
running, `run` installs a SIGTERM handler with `loop.add_signal_handler` that cancels the run task,
which is what asyncio itself does for SIGINT. The resulting cancellation leaves the same way as
Ctrl+C's: the last completed step is printed and traced with `stopped: interrupted`. The message says
"stopped by SIGTERM" and the exit code is 143 (128 + 15), so a supervisor can tell the two apart. The
trace does not: both are a run that someone outside stopped, and a new `stopped` value would mean a
trace schema change for no reader that needs it.

The handler is removed when the loop finishes, so code that calls `main()` from Python gets its own
SIGTERM handling back. Windows has no SIGTERM delivery to an event loop (`add_signal_handler` raises
`NotImplementedError` there), so on Windows nothing changes. The same applies to an event loop outside
the main thread.

The tests that send SIGTERM, in-process and to a real `python -m orchestrator run` subprocess, are
skipped on Windows, where raising SIGTERM would end pytest, and run in CI on Ubuntu.

## Consequences

- The command has been run over a real local HTTP connection, but against a scripted server, not a
  language model.
- Progress is per step, not per task: while parallel workers run, nothing says which of them are done.
  With stderr redirected, nothing is printed during a run unless `--verbose` is given.
- After Ctrl+C the results of the step in progress are lost, including those of parallel workers that
  had already finished. SIGTERM is handled the same way on Linux and macOS only; on Windows it still
  ends the process without a timeline or trace.
