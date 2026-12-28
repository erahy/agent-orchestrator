# ADR 0010: Tool calls inside a worker attempt

- Status: accepted
- Date: 2026-12-17 (decision 4 extended on 2026-12-28)
- Amends: ADR 0002 (what one worker attempt is)

## Context

`Task.required_tools` was only a list of names in the worker prompt. A worker could not do anything
a single model call cannot, so a task such as "compute the yearly cost from these figures" relied on
the model's arithmetic. ADR 0002 defined an attempt as one model call under a timeout.

## Decisions

### 1. Tools are opt-in per graph

`build_graph(..., tools=ToolRegistry(...))` turns tool use on. Without a registry nothing changes:
workers make one call for a `WorkerOutput`, the planner accepts any tool name, and the deterministic
demo, whose tasks name tools that do not exist (`search`, `price_feed`), runs as before. The `run`
command passes the built-in registry.

### 2. One attempt becomes a bounded loop of turns

A worker whose task names at least one registered tool asks the model for a `WorkerTurn`: exactly
one of `tool_call` (tool name and JSON arguments) or `output` (the usual `WorkerOutput`). A tool call
is answered in the conversation (the model's turn as an assistant message, the result as a user
message) and the model is asked again. After `ORCH_MAX_TOOL_CALLS` calls (default 5) the next request
asks for a plain `WorkerOutput`, so an attempt makes at most `max_tool_calls + 1` model calls. Every
requested call counts, including refused ones, so a model that keeps asking for a forbidden tool
cannot loop.

The existing attempt timeout covers the whole loop, tool execution included. Retries, the judge and
reassignment see an attempt exactly as before: one `WorkerResult` or one `TaskFailure`.

A single-turn schema (`WorkerTurn` with two optional fields and a check that exactly one is set) was
chosen over a discriminated union because it gives a flat JSON schema that small local models and
`json_schema` response formats handle well. Native OpenAI tool calling was not used: it would tie the
provider protocol to one vendor's message format, and the `StructuredModel` contract stays
"messages in, validated schema out".

### 3. Tool problems are data for the model, not failures of the attempt

A call to a tool the task did not list, or that is not registered, is refused; arguments that do not
validate against the tool's input model, a `ToolError` from the tool and any other exception from the
tool are reported back as text. The model can correct itself or finish without the tool. None of
these fails the attempt; only the existing causes do (provider exception, timeout, invalid output).
Every call is a trace event: `tool_called` with the result, or `tool_failed` with the reason
(`not_allowed`, `invalid_arguments`, `tool_error`, `exception`).

### 4. The planner sees the registry and must stay inside it

With a registry, the planner prompt lists each tool with its description, and a plan naming an
unknown tool is rejected as `invalid_plan` (issue code `unknown_tool`) and re-asked like a cycle.
A worker only offers tools that are both listed on its task and registered, which also covers
replacement tasks written by `reassign`, whose tool names are not checked.
(Changed on 2026-12-28: see the addendum.)

### 5. First tool: an offline calculator that never calls `eval`

`calculator` parses the expression with `ast` and evaluates only numbers, `+ - * / // % **`, unary
signs, parentheses and `abs`, `round`, `min`, `max`, `sqrt`. Integer results above 1024 bits,
exponents above 100, non-finite floats and expressions over 200 characters are refused, so one call
cannot exhaust memory or time. It has no side effects, so retrying an attempt cannot repeat an
action in the world. Tools with side effects (HTTP, files) need an idempotency rule first and are
out of scope here.

### 6. Second tool: dates, without a clock (added 2026-12-19)

`date_calculator` takes `start` and either `end` (how many days between them) or any of `years`,
`months`, `weeks`, `days` (the date that far away). Both questions share one flat schema, for the
same reason as `WorkerTurn`. Years and months move first, then weeks and days; a day the target
month does not have becomes that month's last day. Only `YYYY-MM-DD` is accepted: Pydantic would
otherwise read a number as a timestamp.

It does not offer today's date. A tool that read the clock could answer a retried attempt
differently from the first one, and a trace could not be checked later. Working days are left out
because they need a holiday calendar the tool does not have.

## Consequences

- A worker attempt with tools costs more model calls; `ORCH_WORKER_TIMEOUT_SECONDS` must cover them.
- Tool results enter the trace verbatim (truncated to 500 characters). A tool that returns secrets
  would leak them into `run.json`; the calculator cannot.
- The judge sees the final output only, not the tool transcript.

## Addendum (2026-12-28): replacement tasks are checked too

Decision 4 left the tool names of a replacement task unchecked. A replacement naming a tool that does not
exist was accepted, and its worker then ran without it: the run spent its only replacement on a task that
could not be done as written, and nothing in the trace said so.

- With a registry, the `reassign` request ends with the same list of tools as the planner's, and an
  unknown name makes the reply an `invalid_replacement`. It goes back with the reasons, in the same
  message as any other problem with the reply, within the bound of ADR 0006's addendum.
- When every try names an unknown tool, the reassignment fails and the task stays abandoned. Dropping
  the unknown name and running the task anyway was not chosen: its instructions were written for that tool.
- Without a registry nothing is checked, as for plans. The worker's own filter stays, because a task can
  also reach it from a plan built without the planner node.
