# ADR 0009: Structured logging with run and task context

- Status: accepted
- Date: 2026-12-16
- Amends: ADR 0007 (run trace schema version 2), ADR 0008 (`run` command output)

## Context

Workers run in parallel in one event loop and share one model client. A provider warning such as
"request failed (HTTP 503); retry 1/2" did not say which task it belonged to, and there was no way
to match a log file with the trace of the same run.

## Decisions

### 1. The nodes set the context, the formatters read it

`log_context(node=..., task_id=..., attempt=...)` keeps fields in a context variable. Each asyncio
task has its own copy, so parallel workers and the judge's concurrent reviews do not mix. Code
below the nodes, such as the provider, needs no task parameter to be tagged. Passing ids through
`StructuredModel.generate` was rejected: it would put orchestration details in the provider
protocol for the sake of a log line.

The formatter reads the variable while the record is being written, in the code path that logged
it. A handler that formats later or in another thread (`QueueHandler`) would lose the context.

### 2. A random run id in the state, exported in the trace

`run_objective` creates a 12-digit hexadecimal id, stores it under `run_id` in the graph state and
sets it as log context. It is in the state because `RunTrace` mirrors the state (ADR 0007), so the
export needs no side channel. A graph invoked directly, like the demo, has no run id.

The trace layout changed, so `schema_version` is now 2 and version 1 files are refused, as ADR 0007
decided for any layout change.

### 3. `--log-format json` covers everything on stderr

With `json`, the command's own warnings and errors are log records too, so a consumer can parse
every line. Argument errors from argparse are the exception: they happen before the option is
known. `--verbose` still decides between decisions (INFO) and problems only (WARNING). Text stays
the default and shows node, task and attempt in brackets after the message; the run id is omitted
there because a terminal shows one run.

### 4. Logging is set up for the call and undone

`logging_to` adds one handler to the root logger and removes it afterwards. `logging.basicConfig`
did nothing when the host process had already configured logging, so the command's warnings could
silently go elsewhere; a test that relied on that was asserting an empty stderr and was corrected.

## Consequences

- No new dependency; the two formatters are about 40 lines.
- Failure messages are logged verbatim, as before, so they can name the endpoint that failed.
  Objectives, prompts and model replies are not logged, but a rejected plan's validation message
  can quote task ids the model chose.
- Trace events still carry their own timestamps and are not duplicated as log records. The log is
  for following a run, the trace for analysing it afterwards.
