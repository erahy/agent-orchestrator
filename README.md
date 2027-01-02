# agent-orchestrator

[![CI](https://github.com/erahy/agent-orchestrator/actions/workflows/ci.yml/badge.svg)](https://github.com/erahy/agent-orchestrator/actions/workflows/ci.yml)

Multi-agent orchestration on [LangGraph](https://github.com/langchain-ai/langgraph): a planner
breaks an objective into dependent tasks, workers run them in parallel, a judge checks each
result, failed work is retried within fixed bounds, and a synthesizer reports accepted outputs
alongside unresolved issues.

- **Failure is the main feature.** An exception, a timeout, invalid output, a refused tool call or a rejected
  result is recorded with its cause, retried within a bound, and handed back to the planner when retries run out.
- **Nothing loops forever.** Every model call, retry and reassignment has a limit, and a run that cannot recover
  ends as `partial` or `failed` with the reasons.
- **Every run can be read afterwards.** The state goes to one JSON trace, which `show` prints as a timeline.

**Not yet proven:** no live language model has run in this repository. The demo and the tests use scripted models,
which replay prepared replies, and the OpenAI-compatible provider has only met mocked and scripted servers. See
[CHANGELOG.md](CHANGELOG.md) for what works and what is unverified.

## Quick start

Needs Python 3.12 or newer, and no model server or key:

```powershell
git clone https://github.com/erahy/agent-orchestrator
cd agent-orchestrator
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]" -c constraints.txt
.venv\Scripts\python -m orchestrator.demo --trace-out runs\demo.json    # one run with every kind of failure
.venv\Scripts\python -m orchestrator show runs\demo.json                # the same run, read back from its trace
```

The [failure demo](#failure-demo) explains what it prints. From there: [one failing task,
step by step](docs/architecture.md#one-failing-task-step-by-step), [the graph](docs/graph.md),
[an objective of your own on a real model](#using-a-real-model), or [a run that cannot
recover](#when-recovery-fails).

## Setup

Requires Python 3.12+ (developed on 3.14; CI runs the checks below on Ubuntu with 3.12 and 3.14).
From the repository root on Windows:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]" -c constraints.txt
```

On macOS/Linux use `.venv/bin/python` instead of `.venv\Scripts\python`.

`constraints.txt` pins the versions the checks last passed with, and CI and the Docker image install the
same ones. Without `-c constraints.txt`, pip takes the newest versions that the ranges in
`pyproject.toml` allow.

## Commands

```powershell
.venv\Scripts\python -m pytest          # tests
.venv\Scripts\python -m ruff check .    # lint
.venv\Scripts\python -m ruff format .   # format (use --check in CI)
.venv\Scripts\python -m mypy src        # strict type check
```

## Docker

```powershell
docker build -t agent-orchestrator .
docker run --rm agent-orchestrator      # the failure demo: scripted models, no network needed
```

The image holds the installed package on `python:3.12-slim` without the development dependencies and
runs as a non-root user. CI builds it on every push and runs the demo in it with no network.

`run` takes its settings as environment variables. From inside a container, a model server on the
host is at `host.docker.internal`, not `localhost`:

```powershell
docker run --rm `
    -e ORCH_MODEL_PROVIDER=openai_compatible -e ORCH_MODEL_NAME=llama3.1:8b `
    -e ORCH_MODEL_BASE_URL=http://host.docker.internal:11434/v1 `
    -v "${PWD}/runs:/home/app/runs" `
    agent-orchestrator python -m orchestrator run "Compare three vector databases" --trace-out runs/run.json
```

With Docker Engine on Linux, add `--add-host host.docker.internal:host-gateway`, make the model
server listen on an address the container can reach, and make `runs` writable for user id 10001. This
was checked on Docker Desktop with the scripted test server on the host, not with a real model.

`docker stop` sends SIGTERM. `run` treats it like Ctrl+C: the run is cancelled, the timeline up to the
last completed step is printed, the trace in the mounted folder is written with `"stopped":
"interrupted"`, and the exit code is 143. Leave the default 10-second grace period or longer
(`docker stop -t 30`), since closing the run waits for the model call in progress to be cancelled.
On Windows outside a container, Python cannot hand SIGTERM to the event loop, so there it still ends
the process at once.

## Running a plan

All four models below are `ScriptedModel`s (deterministic replay, not an LLM). Worker and judge
models are keyed by task id so concurrent calls replay deterministically.

```python
import asyncio

from orchestrator.config import OrchestratorSettings
from orchestrator.graph import build_graph, run_config
from orchestrator.providers import Delayed, ScriptedModel
from orchestrator.workers import task_script_key

plan = {
    "objective": "Write a report",
    "tasks": [
        {"id": "research", "title": "Research", "instructions": "Collect sources."},
        {"id": "outline", "title": "Outline", "instructions": "Plan sections."},
        {
            "id": "write",
            "title": "Write",
            "instructions": "Draft it.",
            "depends_on": ["research", "outline"],
        },
    ],
}
workers = ScriptedModel.keyed(
    {
        "research": [
            {"summary": "Found 1 source"},
            {"summary": "Found 3 sources", "data": {"sources": 3}},
        ],
        "outline": [Delayed(60, {"summary": "too slow"})] * 2,  # exceeds the timeout twice
        "write": [{"summary": "Draft written"}],
    },
    key=task_script_key,
)
judge = ScriptedModel.keyed(
    {
        "research": [
            {"decision": "revise", "reasons": ["one source is not enough"]},
            {"decision": "accept"},
        ],
    },
    key=task_script_key,
)
synthesizer = ScriptedModel(
    [
        {
            "summary": "Three sources found; no outline or draft yet.",
            "contributions": [{"task_id": "research", "used_for": "source list"}],
        }
    ]
)
# max_reassignments=0: outline stays abandoned (the failure demo below shows reassignment).
settings = OrchestratorSettings(worker_timeout_seconds=1, max_task_retries=1, max_reassignments=0)
graph = build_graph(
    ScriptedModel([plan]),
    settings,
    worker_model=workers,
    judge_model=judge,
    synthesizer_model=synthesizer,
)
final = asyncio.run(graph.ainvoke({"objective": "Write a report"}, config=run_config(settings)))
print(final["task_status"])  # research succeeded, outline abandoned, write pending
print(final["results"]["research"].attempt)  # 2: revised once with the judge's feedback
print([(f.task_id, f.attempt, f.kind) for f in final["task_failures"]])  # outline 1 and 2: timeout
report = final["final_report"]
print(report.outcome, report.accepted)  # partial ('research',)
for issue in report.unresolved:
    print(issue.kind, issue.task_id, issue.detail)
# abandoned outline attempt 2 failed (timeout, TimeoutError): no response within 1s
# blocked write not run: depends on abandoned outline
```

`worker_model`, `judge_model` and `synthesizer_model` default to the planner's model, which is
what a single real provider would use.

## Using a real model

`OpenAICompatibleModel` talks to any server that implements the OpenAI `/chat/completions` API;
the default base URL is a local [Ollama](https://ollama.com) server. **Not yet verified live:**
the provider is tested against `httpx.MockTransport` (request shape, JSON parsing, retries, error
mapping, a full graph run) and, through the `run` command, against a scripted HTTP server on
localhost; no run against Ollama or a hosted API has been made on the development machine yet.

| Variable | Default | Meaning |
|---|---|---|
| `ORCH_MODEL_PROVIDER` | `scripted` | set to `openai_compatible` |
| `ORCH_MODEL_BASE_URL` | `http://localhost:11434/v1` | API base URL; `/chat/completions` is appended |
| `ORCH_MODEL_NAME` | none (required) | model sent in each request |
| `ORCH_MODEL_API_KEY` | unset | bearer token; the header is sent only when set |
| `ORCH_MODEL_REQUEST_TIMEOUT_SECONDS` | `60` | timeout of one HTTP request |
| `ORCH_MODEL_MAX_RETRIES` | `2` | extra attempts after 429, 5xx or a transport error |
| `ORCH_MODEL_RETRY_BASE_DELAY_SECONDS` | `1` | first backoff delay, doubled per retry |
| `ORCH_MODEL_RESPONSE_FORMAT` | `json_schema` | `json_schema`, `json_object` or `none` |
| `ORCH_MAX_TOOL_CALLS` | `5` | tool calls one worker attempt may request (1-20) |

Example with Ollama (after `ollama pull llama3.1:8b`):

```powershell
$env:ORCH_MODEL_PROVIDER = "openai_compatible"
$env:ORCH_MODEL_NAME = "llama3.1:8b"
$env:ORCH_PLANNER_TIMEOUT_SECONDS = "180"  # local models are often slower than the defaults
$env:ORCH_WORKER_TIMEOUT_SECONDS = "120"
$env:ORCH_JUDGE_TIMEOUT_SECONDS = "120"
$env:ORCH_SYNTHESIZER_TIMEOUT_SECONDS = "180"
.venv\Scripts\python -m orchestrator run "Compare three vector databases and recommend one" --trace-out runs\run.json
```

The command first asks the server for its model list, and stops there with one line if the server
cannot be reached or refuses the key. Then it runs the graph and prints the timeline and the final
report in the format shown under [Failure demo](#failure-demo). `--trace-out` also writes the
[run trace](#run-trace); `--verbose` logs each decision to stderr while the run is in progress.

Without `--verbose`, a run started in a terminal shows one line on stderr per completed graph step, so
you can see which tasks are being worked on:

```text
planning
step 1: planner: 3 task(s) planned
step 2: scheduler: started facts, risks
step 3: worker: finished facts, risks
step 4: judge: 2 of 3 task(s) accepted so far
step 5: scheduler: started brief
```

The numbers count towards `ORCH_MAX_GRAPH_STEPS`; a step that had nothing to do has no line. Nothing
of this is written when stderr is redirected or with `--log-format json`.

With `--log-format json` everything the run writes to stderr is one JSON object per line. Without
`--verbose` that is problems only, for example a retry inside one of several parallel workers
(recorded against the scripted test server, not a model):

```json
{"run_id": "e3e5744e9bd8", "node": "worker", "task_id": "risks", "attempt": 1, "timestamp": "2026-12-16T08:18:54.834+00:00", "level": "warning", "logger": "orchestrator.providers.openai_compatible", "message": "model test-model request failed (HTTP 503); retry 1/2 in 0.00s"}
```

The `run_id` is also in the run trace.

| Exit code | Meaning |
|---|---|
| 0 | outcome `complete` |
| 1 | outcome `partial` or `failed`, the run hit `ORCH_MAX_GRAPH_STEPS` (the timeline up to that point is still printed and traced), or the trace file could not be written |
| 2 | nothing was run: arguments, settings, or the model server |
| 130 | interrupted with Ctrl+C; the timeline up to the last completed step is still printed and traced |
| 143 | stopped by SIGTERM (`docker stop`, `kill`), on Linux and macOS; handled like Ctrl+C otherwise |

A step is completed when all of its parallel workers are, so after Ctrl+C the result of a worker that
had finished while its neighbour was still running is not kept. Tasks that were in progress are left
as `running`.

The same from Python:

```python
import asyncio

from orchestrator.config import OrchestratorSettings
from orchestrator.graph import build_graph, run_config
from orchestrator.providers import OpenAICompatibleModel


async def main(objective: str) -> None:
    settings = OrchestratorSettings()
    # One model for every role; its calls share one HTTP client, closed when the block ends.
    async with OpenAICompatibleModel.from_settings(settings) as model:
        graph = build_graph(model, settings)
        final = await graph.ainvoke({"objective": objective}, config=run_config(settings))
    print(final["final_report"])


asyncio.run(main("Compare three vector databases and recommend one"))
```

Every request puts the JSON schema of the expected output in the system prompt and, by default,
also sends it as `response_format: {"type": "json_schema", ...}`. If a server rejects that, set
`ORCH_MODEL_RESPONSE_FORMAT=json_object` (JSON mode) or `none`. Replies that are not valid JSON
for the schema (one leading `<think>...</think>` block and one surrounding ```` ```json ```` fence
are tolerated) raise
`InvalidModelOutputError`, so the planner re-asks and workers retry as with scripted models.
HTTP 429, 5xx and connection errors are retried with backoff; any other 4xx (wrong model name,
bad key) fails at once with `ProviderRequestError`. The API key is never logged.

## Failure demo

```powershell
.venv\Scripts\python -m orchestrator.demo
```

Runs the default scenario, `--scenario recovery`: a five-task plan (six tasks after the reassignment) with scripted models (no LLM, no
network, no randomness; about two seconds including interpreter start-up) and the built-in tool
registry (`default_tools()`), and prints a timeline built from the run's trace,
then the final report:

- `sources` raises `ConnectionError` on attempt 1, succeeds on attempt 2 and is accepted;
- `prices` exceeds the 0.2 s per-attempt timeout on all three attempts and is abandoned; the
  planner replaces it with `quotes` (installer quotes instead of the price feed), which succeeds
  and is accepted;
- `figures` returns schema-invalid output, then a result the judge asks to revise, then a revised
  result the judge accepts;
- `budget` (allowed tool: `calculator`) reads the accepted `figures` result, asks for `search`,
  which its task does not list (refused as `not_allowed` and reported back to the model), then
  calls the calculator and returns the price after subsidy from its result, which the judge
  accepts;
- `compare` depended on `prices`; it is re-pointed to `quotes` and runs once `quotes` is
  accepted, so the run ends `complete` with the reassignment listed in the report.

Settings are fixed in code (`demo_settings()`), so `ORCH_*` variables and `.env` do not change
the run. Each failure line says what failed and why (error type and message), how it was
detected, and the status change; the scheduler lines show the retry decision and its cause, and
the judge lines the verdict on each recovered result, the `reassign` line the replacement and
the re-pointed tasks, and the tool lines each call with its arguments and result or the reason it
was refused. The actual output, after the plan listing:

```text
Timeline
  planner     plan accepted on attempt 1: sources, prices, figures, budget, compare

  scheduler   dispatch sources attempt 1  [pending -> running]
  scheduler   dispatch prices attempt 1  [pending -> running]
  scheduler   dispatch figures attempt 1  [pending -> running]
  worker      sources attempt 1 FAILED (exception)  [running -> failed]
              why: ConnectionError: search service reset the connection
              detected: the worker caught the exception raised by the model call
  worker      prices attempt 1 FAILED (timeout)  [running -> failed]
              why: TimeoutError: no response within 0.2s
              detected: the per-attempt deadline expired and the worker cancelled the call
  worker      figures attempt 1 FAILED (invalid_output)  [running -> failed]
              why: InvalidModelOutputError: model output is not a valid WorkerOutput: summary: Field
                required; figures: Extra inputs are not permitted
              detected: the response did not validate against the WorkerOutput schema

  scheduler   sources: retry as attempt 2  [failed -> retrying]
              because: attempt 1 failed (exception, ConnectionError)
  scheduler   prices: retry as attempt 2  [failed -> retrying]
              because: attempt 1 failed (timeout, TimeoutError)
  scheduler   figures: retry as attempt 2  [failed -> retrying]
              because: attempt 1 failed (invalid_output, InvalidModelOutputError)
  scheduler   dispatch sources attempt 2  [retrying -> running]
  scheduler   dispatch prices attempt 2  [retrying -> running]
  scheduler   dispatch figures attempt 2  [retrying -> running]
  worker      sources attempt 2 returned a valid result  [running -> succeeded]
  worker      prices attempt 2 FAILED (timeout)  [running -> failed]
              why: TimeoutError: no response within 0.2s
              detected: the per-attempt deadline expired and the worker cancelled the call
  worker      figures attempt 2 returned a valid result  [running -> succeeded]
  judge       sources attempt 2: verdict accept
  judge       figures attempt 2: verdict revise
              - state units for every figure
              - cite the page each figure comes from

  scheduler   prices: retry as attempt 3  [failed -> retrying]
              because: attempt 2 failed (timeout, TimeoutError)
  scheduler   figures: retry as attempt 3  [succeeded -> retrying]
              because: the judge asked to revise attempt 2: state units for every figure; cite the
                page each figure comes from
  scheduler   dispatch prices attempt 3  [retrying -> running]
  scheduler   dispatch figures attempt 3  [retrying -> running]
  worker      prices attempt 3 FAILED (timeout)  [running -> failed]
              why: TimeoutError: no response within 0.2s
              detected: the per-attempt deadline expired and the worker cancelled the call
  worker      figures attempt 3 started with the judge's feedback
              - state units for every figure
              - cite the page each figure comes from
  worker      figures attempt 3 returned a valid result  [running -> succeeded]
  judge       figures attempt 3: verdict accept

  scheduler   prices: ABANDONED, retry budget exhausted after 3 attempt(s)  [failed -> abandoned]
              last cause: attempt 3 failed (timeout, TimeoutError)

  reassign    prices: REASSIGNED to new task quotes  [quotes: pending]
              because: attempt 3 failed (timeout, TimeoutError): no response within 0.2s
              new task: Collect installer quotes (depends on none)
              re-pointed to quotes: compare

  scheduler   dispatch quotes attempt 1  [pending -> running]
  scheduler   dispatch budget attempt 1  [pending -> running]
  worker      quotes attempt 1 returned a valid result  [running -> succeeded]
  worker      budget attempt 1 tool call search REFUSED (not_allowed)
              why: 'search' is not allowed for this task; allowed: calculator
              reported back to the model
  worker      budget attempt 1 called calculator
              arguments: {"expression": "27500 * (100 - 50) / 100"}
              result: {"value": 13750.0}
  worker      budget attempt 1 returned a valid result  [running -> succeeded]
  judge       quotes attempt 1: verdict accept
  judge       budget attempt 1: verdict accept

  scheduler   dispatch compare attempt 1  [pending -> running]
  worker      compare attempt 1 returned a valid result  [running -> succeeded]
  judge       compare attempt 1: verdict accept

  scheduler   nothing left to dispatch, run finished
              succeeded: sources, quotes, figures, budget, compare
              abandoned: prices (reassigned to quotes)

  synthesizer final report built: outcome complete, accepted sources, quotes, figures, budget,
              compare

Final report
  outcome:  complete
  accepted: sources, quotes, figures, budget, compare
  summary:  Two 2026 reports put the average installed heat-pump price at EUR 27,500, with up to 50%
            covered by the federal subsidy (EUR 13,750 after subsidy); current installer quotes are
            5.5% higher (median EUR 29,000).
  contributions:
    sources   the reports the figures come from
    figures   average price and subsidy rate
    budget    price after subsidy
    quotes    current market price
    compare   reported versus quoted price
  reassignments:
    prices    replaced by quotes
      after: attempt 3 failed (timeout, TimeoutError): no response within 0.2s
  unresolved issues: none
```

### When recovery fails

```powershell
.venv\Scripts\python -m orchestrator.demo --scenario unrecovered
```

The second scenario reaches every bound. `prices` times out three times and is abandoned. The
planner's first replacement needs a tool that is not registered, so it is sent back once and
corrected. The replacement `quotes` then fails as well: one exception, then two results the judge
does not accept. The one replacement allowed for `prices` is spent, so the run stops trying.
`compare` waits on `quotes` and never runs. The report is `partial`: it answers from `figures`
alone and names what is missing, and the orchestrator adds those issues itself, whatever the
synthesizer's model says. The exit code is still 0, because the run ended with a report. The output
from the first abandoned task on:

```text
  scheduler   prices: ABANDONED, retry budget exhausted after 3 attempt(s)  [failed -> abandoned]
              last cause: attempt 3 failed (timeout, TimeoutError)

  reassign    prices: replacement attempt 1 FAILED, asking again
              why: invalid_replacement: task 'quotes' requires unknown tool 'web_search' (available:
                calculator, date_calculator)
  reassign    prices: REASSIGNED to new task quotes  [quotes: pending]
              because: attempt 3 failed (timeout, TimeoutError): no response within 0.2s
              new task: Collect installer quotes (depends on none)
              re-pointed to quotes: compare

  scheduler   dispatch quotes attempt 1  [pending -> running]
  worker      quotes attempt 1 FAILED (exception)  [running -> failed]
              why: ConnectionError: installer directory refused the connection
              detected: the worker caught the exception raised by the model call

  scheduler   quotes: retry as attempt 2  [failed -> retrying]
              because: attempt 1 failed (exception, ConnectionError)
  scheduler   dispatch quotes attempt 2  [retrying -> running]
  worker      quotes attempt 2 returned a valid result  [running -> succeeded]
  judge       quotes attempt 2: verdict revise
              - the quotes are from 2023, the task asks for 2026

  scheduler   quotes: retry as attempt 3  [succeeded -> retrying]
              because: the judge asked to revise attempt 2: the quotes are from 2023, the task asks
                for 2026
  scheduler   dispatch quotes attempt 3  [retrying -> running]
  worker      quotes attempt 3 started with the judge's feedback
              - the quotes are from 2023, the task asks for 2026
  worker      quotes attempt 3 returned a valid result  [running -> succeeded]
  judge       quotes attempt 3: verdict revise
              - one quote is not enough for a median

  scheduler   quotes: ABANDONED, retry budget exhausted after 3 attempt(s)  [succeeded -> abandoned]
              last cause: the judge asked to revise attempt 3: one quote is not enough for a median
  scheduler   quotes: reassignment FAILED
              why: reassignment budget spent: 1 of 1 replacement(s) already made for 'prices'
              the task stays abandoned; tasks that depend on it stay blocked
  scheduler   nothing left to dispatch, run finished
              succeeded: figures
              abandoned: prices (reassigned to quotes), quotes
              blocked: compare (waits on abandoned quotes)

  synthesizer final report built: outcome partial, accepted figures

Final report
  outcome:  partial
  accepted: figures
  summary:  Public reports put the average installed heat-pump price in Germany at EUR 27,500.
            Current market prices could not be established.
  contributions:
    figures   average installed price
  reassignments:
    prices    replaced by quotes
      after: attempt 3 failed (timeout, TimeoutError): no response within 0.2s
    quotes    not replaced: reassignment budget spent: 1 of 1 replacement(s) already made for
      'prices'
      after: attempt 3 rejected by the judge (revise): one quote is not enough for a median
  unresolved issues:
    abandoned [quotes]: attempt 3 rejected by the judge (revise): one quote is not enough for a
      median
    blocked [compare]: not run: depends on abandoned quotes
    model_noted: The reported average has not been compared with current quotes.
```

### Using it in tests

`run_demo(scenario)` returns the final graph state and `render_timeline(state)` renders it, so tests
(`tests/test_demo.py`) assert the exact event sequence and report without parsing stdout. The
timeline contains no timestamps or durations, so two runs print the same text.

## Run trace

```powershell
.venv\Scripts\python -m orchestrator.demo --trace-out run.json
```

prints the same timeline and also writes the run to `run.json` (one more line names the file).
From code, `write_run_trace(state, path)` does the same for the final state of any run, and
`load_run_trace(path)` returns it as a `RunTrace`. To read such a file as text, print it as the
timeline and final report the run printed when it ended:

```powershell
.venv\Scripts\python -m orchestrator show run.json
```

It needs no settings and no model. For a run that was interrupted or reached its step limit, a note on
stderr says so. The exit code is 0 when the run was shown, whatever its outcome, and 2 when the file is
missing, damaged or from another trace version. In Python:

```python
from pathlib import Path

from orchestrator.tracing import load_run_trace

run = load_run_trace(Path("run.json"))
print(run.final_report.outcome)  # complete
print([(f.task_id, f.attempt, f.kind.value) for f in run.task_failures if f.kind == "timeout"])
# [('prices', 1, 'timeout'), ('prices', 2, 'timeout'), ('prices', 3, 'timeout')]
```

The file has one key per key of the graph state plus `schema_version`. This is the demo's file
(954 lines), shortened: `...` marks entries left out, everything shown is as written.

```json
{
  "final_report": {
    "accepted": ["sources", "quotes", "figures", "budget", "compare"],
    "contributions": [{"task_id": "sources", "used_for": "the reports the figures come from"}, ...],
    "objective": "Brief on residential heat-pump prices in Germany for 2026",
    "outcome": "complete",
    "reassignments": [...],
    "summary": "Two 2026 reports put the average installed heat-pump price at EUR 27,500, ...",
    "unresolved": []
  },
  "objective": "Brief on residential heat-pump prices in Germany for 2026",
  "plan": {
    "objective": "Brief on residential heat-pump prices in Germany for 2026",
    "tasks": [
      ...,
      {
        "context_keys": [],
        "depends_on": ["figures"],
        "id": "budget",
        "instructions": "Compute the average installed price after the subsidy from the extracted figures.",
        "required_tools": ["calculator"],
        "title": "Compute the net price after subsidy"
      },
      ...
    ]
  },
  "planner_failures": [],
  "reassignments": [
    {
      "abandoned_id": "prices",
      "failure": null,
      "origin_id": "prices",
      "reason": "attempt 3 failed (timeout, TimeoutError): no response within 0.2s",
      "replacement_id": "quotes",
      "timestamp": "2026-12-17T15:14:00.152651Z"
    }
  ],
  "results": {
    "quotes": {
      "attempt": 1,
      "data": {"median_price_eur": 29000, "quotes": 12},
      "summary": "12 installer quotes for 2026, median installed price EUR 29,000",
      "task_id": "quotes"
    },
    ...
  },
  "review_failures": [],
  "run_id": null,
  "schema_version": 4,
  "stopped": null,
  "task_failures": [
    {
      "attempt": 1,
      "error_type": "ConnectionError",
      "kind": "exception",
      "message": "search service reset the connection",
      "task_id": "sources",
      "timestamp": "2026-12-17T15:13:59.533101Z"
    },
    ...
  ],
  "task_status": {
    "budget": "succeeded",
    "compare": "succeeded",
    "figures": "succeeded",
    "prices": "abandoned",
    "quotes": "succeeded",
    "sources": "succeeded"
  },
  "trace": [
    ...,
    {
      "detail": {"attempt": 3, "elapsed_ms": 202, "error_type": "TimeoutError", "kind": "timeout", "message": "no response within 0.2s"},
      "event": "attempt_failed",
      "node": "worker",
      "task_id": "prices",
      "timestamp": "2026-12-17T15:14:00.146477Z"
    },
    ...,
    {
      "detail": {"cause": "failure", "error_type": "TimeoutError", "failed_attempt": 3, "kind": "timeout", "reason": "retry budget exhausted after 3 attempt(s)"},
      "event": "task_abandoned",
      "node": "scheduler",
      "task_id": "prices",
      "timestamp": "2026-12-17T15:14:00.149443Z"
    },
    {
      "detail": {"abandoned": "prices", "depends_on": [], "origin": "prices", "reason": "attempt 3 failed (timeout, TimeoutError): no response within 0.2s", "replacement": "quotes", "repointed": ["compare"], "title": "Collect installer quotes"},
      "event": "task_reassigned",
      "node": "reassign",
      "task_id": "prices",
      "timestamp": "2026-12-17T15:14:00.152729Z"
    },
    ...,
    {
      "detail": {"arguments": {"query": "BEG heat-pump subsidy cap 2026"}, "attempt": 1, "call": 1, "message": "'search' is not allowed for this task; allowed: calculator", "reason": "not_allowed", "tool": "search"},
      "event": "tool_failed",
      "node": "worker",
      "task_id": "budget",
      "timestamp": "2026-12-17T15:14:00.159418Z"
    },
    {
      "detail": {"arguments": {"expression": "27500 * (100 - 50) / 100"}, "attempt": 1, "call": 2, "result": {"value": 13750.0}, "tool": "calculator"},
      "event": "tool_called",
      "node": "worker",
      "task_id": "budget",
      "timestamp": "2026-12-17T15:14:00.159710Z"
    },
    ...
  ],
  "verdicts": {
    "figures": {"attempt": 3, "decision": "accept", "reasons": [], "task_id": "figures"},
    ...
  }
}
```

In the file every object is written one key per line; short objects are folded onto one line
above. What to know when reading it:

- Keys are sorted at every level, so `plan.tasks`, `trace` and the other lists keep run order
  while `task_status`, `results` and `verdicts` are alphabetical by task id.
- `results` and `verdicts` hold the latest attempt per task. Earlier attempts are in `trace`
  (`attempt_failed`, `result_rejected` with the judge's reasons) and in `task_failures`.
- `trace` has 52 events for the demo, in the order the state holds them. Events of workers that
  ran in the same step are grouped per worker, not sorted by timestamp.
- `run_id` matches the run's log lines. It is set by `run_objective` (so by the `run` command) and
  `null` here because the demo invokes the graph directly.
- `stopped` is `null` when the graph ran to its end, `"step_limit"` when `ORCH_MAX_GRAPH_STEPS` ended
  the run and `"interrupted"` after Ctrl+C. `write_run_trace` takes it as an argument.
- Timestamps are UTC, as recorded by the nodes; they and `elapsed_ms` are the only values that
  differ between two demo runs.
- Apart from `stopped`, the file contains what the run's state contains and nothing about the machine: no paths, host
  name, settings or environment variables. Failure messages are the text of the exception that
  was caught, so with a real provider they can name the endpoint that failed.
- `load_run_trace` raises `UnsupportedRunTraceVersionError` for any `schema_version` other than
  4 and `MalformedRunTraceError` for a file that is not JSON or does not match the schema
  (unknown keys included); both derive from `RunTraceError`.

## What exists today, module by module

- **Domain schema** (`orchestrator.schema`): `Task`, `Plan`, `TaskStatus`, `WorkerOutput`,
  `WorkerResult`, `TaskFailure`, `PlannerFailure`, `JudgeOutput`, `JudgeVerdict`,
  `ReviewFailure`, `Reassignment`, `TraceEvent`, and the synthesis models `SynthesisOutput`,
  `FinalReport`, `UnresolvedIssue`. Pydantic v2, frozen, unknown fields rejected.
- **Graph state** (`orchestrator.state`): a `TypedDict` with reducers so parallel nodes can
  write results, statuses, failures and trace events in the same step without overwriting each
  other. See [ADR 0001](docs/adr/0001-architecture-and-state-design.md).
- **Dependency management** (`orchestrator.planning.dependencies`): validates a plan
  (duplicate ids, unknown dependencies, self-dependencies, cycles with the cycle path),
  computes topological layers, a task's ancestors, the ready set for given statuses, and tasks
  blocked by an abandoned dependency.
- **Provider abstraction** (`orchestrator.providers`): the `StructuredModel` protocol (messages
  plus a Pydantic schema in, validated instance out) and `ScriptedModel`, a deterministic
  provider for tests and demo mode. `ScriptedModel` is not an LLM; it replays pre-scripted
  responses, including malformed output, exceptions and delayed (slow) responses. Scripts can
  be keyed (for workers, by task id) so concurrent callers each replay their own script
  whatever order they are scheduled in. `OpenAICompatibleModel` calls any OpenAI-compatible
  `/chat/completions` endpoint (see [Using a real model](#using-a-real-model) and
  [ADR 0005](docs/adr/0005-openai-compatible-provider.md)).
- **Planner node** (`orchestrator.planning.planner`): asks the model for a `Plan`, validates
  the schema and the dependency graph, records each rejected attempt as a `PlannerFailure`,
  and re-asks up to a configured limit. A call that exceeds `ORCH_PLANNER_TIMEOUT_SECONDS` is
  cancelled and counts as one of those attempts. It never raises for bad output.
- **Workers** (`orchestrator.workers`): the scheduler node runs after the planner and after
  each judge pass. It marks every ready task `running` and the graph fans them out with
  `Send`, one worker per task. A worker gets only its task (including the tool names it may
  use), its attempt number, the results of its direct dependencies plus any ancestor named in
  its `context_keys`, and, on a revision, the judge's reasons. Each attempt runs under
  `ORCH_WORKER_TIMEOUT_SECONDS`; a provider exception, a timeout or output that fails
  validation becomes a `TaskFailure` (kind, error type, message, attempt) and the task is
  marked `failed`, never crashing the run.
- **Worker tools** (`orchestrator.tools`): a `Tool` base class (name, description, Pydantic input
  model), a `ToolRegistry`, and two offline tools: `calculator` parses an arithmetic expression
  with `ast` and never calls `eval` (bounded exponents, integer size and length);
  `date_calculator` counts the days between two ISO dates or moves a date by years, months, weeks
  and days. It never reads the clock, so a task that depends on today's date must state it.
  With `build_graph(..., tools=default_tools())` (the `run` command does this), the planner sees
  the registered tools and a plan or a replacement task naming any other tool is rejected and re-asked; a worker whose
  task lists a registered tool runs a loop of turns: the model returns either a tool call or its
  final output, at most `ORCH_MAX_TOOL_CALLS` calls (default 5) per attempt, all under the
  attempt timeout. A forbidden tool, bad arguments or a tool error is reported back to the model,
  not raised, and every call is a `tool_called` / `tool_failed` trace event shown in the
  timeline. Without a registry, tool names stay plain text in the prompt. The failure demo runs
  with `default_tools()`. See [ADR 0010](docs/adr/0010-worker-tools.md).
- **Judge** (`orchestrator.judge`): runs once after every worker superstep and reviews each new
  result concurrently, each call under `ORCH_JUDGE_TIMEOUT_SECONDS`. The model returns a
  `JudgeOutput` (`accept`, `revise` with reasons, or `retry` with reasons); the orchestrator
  stamps the task id and attempt onto it as a `JudgeVerdict`. If the review itself fails, the judge
  is asked again, up to `ORCH_JUDGE_MAX_ATTEMPTS` calls per result (default 2). If none gives a
  verdict, the result is kept, recorded as a `ReviewFailure` and reported as unreviewed. A failed
  review never costs the worker a retry.
- **Retry policy** (in the scheduler): a failed attempt and a rejected result are handled the
  same way. The task becomes `retrying` while it has used fewer than
  `ORCH_MAX_TASK_RETRIES + 1` attempts, otherwise `abandoned`; dependents never start on a
  rejected result. Every decision is a trace event with its cause (`task_retry_scheduled`,
  `task_abandoned`). See [ADR 0003](docs/adr/0003-judge-and-retries.md).
- **Reassignment** (`orchestrator.planning.reassignment`): when a task is abandoned and its
  lineage (the originally planned task and its replacements) has used fewer than
  `ORCH_MAX_REASSIGNMENTS` replacements (default 1, 0 disables), the scheduler hands it to the
  `reassign` node, which asks the planner's model for one replacement `Task`, giving it the
  objective, the plan, the abandoned task and its failure history (failures and judge
  rejections). A reply is used only if it is a valid `Task` with a new id, depends on no abandoned
  task, names only registered tools (when the graph has a registry) and keeps the plan acyclic; it is inserted into the plan and the abandoned task's
  dependants are re-pointed to it, so they run on its result. The abandoned task stays in the
  plan as `abandoned`. After an unusable reply, an error or a timeout the planner is asked again, up
  to `ORCH_PLANNER_MAX_ATTEMPTS` calls per abandoned task (default 2); an unusable reply goes back
  with the reasons. If none is usable, `reassignment_failed` is recorded and the task and its
  dependants are reported as before; a spent budget is recorded the same way, so a replacement of a
  replacement cannot loop. See
  [ADR 0006](docs/adr/0006-planner-reassignment.md).
- **Synthesizer** (`orchestrator.synthesis`): runs once when nothing is left to dispatch. Only
  results the judge accepted are given to the model, which returns a `SynthesisOutput`
  (summary, what each result contributed, its own limitations). The orchestrator wraps it in a
  `FinalReport` with an outcome (`complete`, `partial`, `failed`) and always appends the
  unresolved issues it can determine itself: planning failure, abandoned tasks with their last
  failure or rejection, blocked tasks, unreviewed results. The report lists every reassignment;
  an abandoned task whose replacement was accepted is not an unresolved issue. A failed
  synthesis call (exception, timeout under `ORCH_SYNTHESIZER_TIMEOUT_SECONDS`, invalid output,
  or a contribution naming a task that was not accepted) is recorded in the trace and asked again,
  up to `ORCH_SYNTHESIZER_MAX_ATTEMPTS` calls (default 2). If none succeeds, the run ends without a
  summary and with one more unresolved issue, not a crash. See
  [ADR 0004](docs/adr/0004-synthesizer.md).
- **Graph** (`orchestrator.graph`):
  `START -> planner -> scheduler -(Send)-> worker -> judge -> scheduler ... -> synthesizer -> END`,
  with `scheduler -> reassign -> scheduler` when an abandoned task is handed to the planner,
  run with a recursion limit taken from settings. Dependents of an abandoned task that is not
  replaced are never dispatched; the `run_finished` trace event and the final report list them
  as blocked.
  See [ADR 0002](docs/adr/0002-worker-execution.md) and the generated diagram with an
  explanation of every node and edge in [docs/graph.md](docs/graph.md).
- **Run trace and graph diagram** (`orchestrator.tracing`): `write_run_trace(state, path)` writes
  everything a run left in the state to one versioned JSON file and `load_run_trace(path)`
  reads it back as a `RunTrace` (see [Run trace](#run-trace)); `render_mermaid(graph)` returns the
  Mermaid source of the compiled graph, which a test keeps identical to the diagram in
  [docs/graph.md](docs/graph.md). See
  [ADR 0007](docs/adr/0007-run-trace-export-and-graph-doc.md).
- **Command line** (`orchestrator.cli`): `python -m orchestrator run "<objective>"` runs an
  objective on the configured model server and prints the timeline and final report (see
  [Using a real model](#using-a-real-model) and [ADR 0008](docs/adr/0008-run-command.md));
  `python -m orchestrator show RUN.json` prints a saved run trace the same way.
- **Structured logging** (`orchestrator.observability`): every log line of a run carries its run
  id, node, task id and attempt, also for parallel workers and for code that knows nothing about
  tasks, such as the provider's retry warnings. `run --log-format json` writes stderr as JSON
  lines. See [ADR 0009](docs/adr/0009-structured-logging.md).
- **Settings** (`orchestrator.config`): `ORCH_*` environment variables, validated, including
  the model endpoint for the HTTP provider. See
  [`.env.example`](.env.example).

## Planned

- More tools; anything with side effects (HTTP, files) needs an idempotency rule first, because
  a retried attempt calls its tools again
- A verified live run against a real model (Ollama or a hosted API)

## Layout

```
Dockerfile                  image for the demo and the run command
src/orchestrator/
  config.py                 settings (ORCH_*)
  schema.py                 domain models
  state.py                  LangGraph state and reducers
  graph.py                  graph assembly and run config
  cli.py                    python -m orchestrator run "<objective>", show RUN.json
  observability.py          log context, JSON and text log formats
  timeline.py               plain-text timeline and final report of a run
  demo.py                   deterministic failure demo (python -m orchestrator.demo)
  demo_scenarios.py         its scripts: a run that recovers and one that cannot
  planning/dependencies.py  plan validation, layers, ready/blocked sets
  planning/planner.py       planner node
  planning/reassignment.py  reassign node: one replacement task for an abandoned task
  workers/scheduler.py      scheduler node: retry policy, reassignment budget, dispatch ready,
                            report blocked
  workers/worker.py         worker node: one attempt under a timeout (with a bounded tool loop
                            when the task lists a registered tool), failures as data
  tools/base.py             Tool, ToolRegistry, ToolError
  tools/calculator.py       calculator tool: ast-based arithmetic, no eval
  tools/dates.py            date_calculator tool: days between dates, date plus an offset
  judge/judge.py            judge node: concurrent reviews, verdicts and review failures
  synthesis/synthesizer.py  synthesizer node: final report from accepted results + issues
  providers/base.py         StructuredModel protocol, Message, InvalidModelOutputError
  providers/scripted.py     ScriptedModel (deterministic replay, single or keyed scripts)
  providers/openai_compatible.py  OpenAICompatibleModel (/chat/completions over httpx)
  providers/factory.py      build_model(settings)
  tracing/export.py         RunTrace, write_run_trace, load_run_trace, restore_state (run.json)
  tracing/graph_doc.py      render_mermaid, python -m orchestrator.tracing.graph_doc
CHANGELOG.md                what works, what is unverified
constraints.txt             the versions the checks last passed with
docs/architecture.md        the state, one failing task step by step, modules and what they use
docs/graph.md               generated Mermaid diagram of the graph, nodes and edges explained
docs/adr/                   architecture decision records
tests/
```
