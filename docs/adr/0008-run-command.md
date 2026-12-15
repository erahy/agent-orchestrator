# ADR 0008: A command that runs a real objective

- Status: accepted
- Date: 2026-12-15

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

## Consequences

- The command has been run over a real local HTTP connection, but against a scripted server, not a
  language model.
- Nothing is printed while a run is in progress unless `--verbose` is given. Verbose output is plain
  log lines; structured logs are a separate step.
- Interrupting a run with Ctrl+C loses its state.
