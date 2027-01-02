# Project Status: agent-orchestrator

Last updated: 2027-01-02 (session 31)

## Objective

Multi-agent orchestration on LangGraph: a planner turns an objective into tasks with
dependencies, workers run independent tasks in parallel, a judge accepts / revises / retries
each result, a recovery path handles failures with bounded retries and reassignment, and a
synthesizer combines accepted outputs and reports unresolved issues. Failure handling is
first-class, with a deterministic demo mode where a worker fails, times out or returns invalid
structured output on purpose.

## Current architecture

```
src/orchestrator/
  config.py        OrchestratorSettings (ORCH_* env vars, frozen, range-checked; provider
                   base URL / model / optional SecretStr key / timeout / retries / format)
  schema.py        Task, Plan, TaskStatus, WorkerOutput/WorkerResult, TaskFailure,
                   PlannerFailure, JudgeOutput/JudgeVerdict, ReviewFailure, TraceEvent
                   (Pydantic, frozen, extra fields rejected)
  state.py         OrchestratorState TypedDict with reducers for parallel writes
  cli.py           python -m orchestrator run "<objective>" [--trace-out PATH] [--verbose]
                   [--log-format text|json]: server check, run, timeline + report; exit 0 complete, 1 incomplete, 2 not started, 130 interrupted
  observability.py log_context (run id, node, task id, attempt in a context variable), JSON and
                   text formatters, logging_to(stream)
  timeline.py      render_timeline(state): plain text from the plan, trace and FinalReport
  demo.py          python -m orchestrator.demo: scripted five-task failure run with the
                   calculator registry (refused tool call, then a calculator call), run_demo()
  graph.py         build_graph(): START -> planner -> scheduler -(Send per ready task)-> worker
                   -> judge -> scheduler ... -> synthesizer -> END; scheduler -> reassign
                   -> scheduler when an abandoned task awaits a replacement; run_config() sets
                   recursion_limit; run_objective() keeps the last state when the limit is hit
  planning/
    dependencies.py  validate_plan, topological layers, ready set, blocked-by-abandoned
    planner.py       planner node: generate (own deadline per call) -> schema + dependency validation
                     -> bounded re-ask
    reassignment.py  reassign node: one replacement Task per abandoned task from the planner
                     model (objective, plan, failure history; same deadline), validated, inserted after the
                     abandoned task, dependants re-pointed; per-lineage budget helpers
  workers/
    worker.py        worker node: one attempt of one task under asyncio.timeout; exceptions,
                     timeouts and invalid output become TaskFailure entries (never raised);
                     with a tool registry, a bounded loop of WorkerTurn replies (tool call or
                     output), tool problems fed back to the model, tool_called / tool_failed events
    scheduler.py     scheduler node: retry policy (failed attempt or rejected result ->
                     retrying / abandoned within ORCH_MAX_TASK_RETRIES), dispatches ready
                     tasks (with revise feedback), reports blocked and unreviewed tasks
  judge/
    judge.py         judge node: reviews every new result concurrently under a timeout;
                     verdicts and review failures as data (never changes task status)
  synthesis/
    synthesizer.py   synthesizer node: accepted results only -> SynthesisOutput from the model;
                     FinalReport (outcome, summary, contributions) with machine-built unresolved
                     issues (planning failed, abandoned, blocked, unreviewed, synthesis failed)
  tools/
    base.py        Tool base class (name, description, pydantic input model), ToolRegistry,
                   ToolError / ToolArgumentsError
    calculator.py  calculator: ast-based arithmetic, never eval; bounded exponent, int size, length
    dates.py       date_calculator: days between ISO dates, date plus an offset; never reads the clock
  providers/
    base.py        StructuredModel protocol (async), InvalidModelOutputError
    scripted.py    ScriptedModel: deterministic replay for tests and demo mode (not an LLM);
                   call-order mode (planner) and keyed mode (one script per task id), Delayed
    openai_compatible.py  OpenAICompatibleModel: httpx client for /chat/completions (Ollama,
                   OpenAI, vLLM); schema in the system prompt + response_format; bounded
                   backoff retries on 429/5xx/transport errors; typed provider errors;
                   list_models() as a one-request usability check; one shared
                   AsyncClient per model, closed by aclose() / `async with`
    factory.py     build_model(settings) for the openai_compatible provider
  tracing/
    export.py      RunTrace (schema_version 4, mirrors OrchestratorState plus `stopped`), build / dump / write /
                   load_run_trace, typed errors for malformed files and unknown versions
    graph_doc.py   render_mermaid(graph); python -m orchestrator.tracing.graph_doc rewrites the
                   mermaid block in docs/graph.md
```

State reducers (ADR 0001, 0003): `results` and `verdicts` merged by task id, highest attempt
wins, two different entries for the same attempt raise; `task_status` dict overlay; failures,
review failures and trace append-only; `objective`/`plan`/`final_report` last value wins.

## Milestones

| # | Roadmap step | Status |
|---|---|---|
| 1 | Repository setup and architecture | Done |
| 2 | State schema | Done |
| 3 | Planner node | Done |
| 4 | Task dependency management | Done |
| 5 | Parallel worker execution | Done (Send fan-out, scoped context, per-attempt timeout) |
| 6 | Structured outputs | Done (planner Plan, worker WorkerOutput, judge JudgeOutput; ids stamped by the orchestrator) |
| 7 | Judge node | Done (concurrent reviews, per-call timeout, bounded re-asks, review failures kept as data) |
| 8 | Conditional graph routing | Done (accept / revise / retry / abandon in the scheduler; scheduler -> synthesizer when nothing is ready) |
| 9 | Retry and recovery mechanisms | Done (every model call is asked again within a bound: planner, judge, synthesizer, replacement tasks; bounded task retries for failures and rejections; planner reassignment of abandoned tasks bounded per lineage, ADR 0006) |
| 10 | Deterministic failure simulation | Done (`python -m orchestrator.demo`: exception, timeout, invalid output, revise, abandon -> reassign -> recovered dependant, refused tool call -> calculator call; `--scenario unrecovered`: abandoned replacement, spent budget, blocked dependant, outcome `partial`) |
| 11 | Execution tracing | Done (TraceEvent list in state; versioned `run.json` export, `demo --trace-out`, read back by `show`; JSON or text logs tagged with run, node, task and attempt, ADR 0009) |
| 12 | Graph visualization | Done (`docs/graph.md` generated from the compiled graph, kept in sync by a test) |
| 13 | Integration and end-to-end tests | Partial (graph runs: layers, timeouts, parallelism, retry-then-success, revise with feedback, budget exhausted, judge failure, final report; the `run` command as a process against a scripted HTTP server, also with a worker that fails for good and is reassigned, read back by `show`) |
| 14 | Documentation and deployment | Partial (README, ADRs 0001-0010, graph doc, `docs/architecture.md`, CI on GitHub Actions, Docker image for the demo and `run`, `docker stop` keeps a run's state on Linux; quick start and `CHANGELOG.md`; `constraints.txt` for CI and the image; no release) |
| – | Worker tools | Done for offline tools (ADR 0010: registry, check of plans and replacement tasks, bounded tool loop, calculator, date calculator; the calculator is shown in the failure demo); no tool with side effects |
| – | Real model provider | Done in code (OpenAI-compatible, ADR 0005); tested with mocked HTTP and a scripted localhost server, no live run yet |
| – | Final synthesizer (project requirement 5) | Done (ADR 0004) |

Delivery schedule position (2026-12-17): Week 3 (Advanced capabilities, Dec 17–23). Parallel workers and
structured state, Week 3's items, were done in Week 1; workers can now call tools. Still missing for the
Definition of done: a verified live provider run and the v1.0 release. The Docker image was added on
2026-12-18.

Earlier: Week 2 (Core functionality, Dec 10–16). Ahead of plan: judge, retries
and the synthesizer were scheduled for Weeks 2–4. Still missing for the Definition of done: a verified live provider run, worker tools, Docker.

## Completed tasks

- 2026-12-03: tooling (hatchling, ruff, mypy strict, pytest), settings, domain schema, graph
  state with reducers (verified with a real 4-way Send fan-out test), dependency validation
  and scheduling helpers, StructuredModel protocol, ScriptedModel, planner node with bounded
  re-ask, minimal compiled graph.
- 2026-12-04: keyed ScriptedModel (deterministic under concurrency), WorkerOutput schema
  (task id and attempt are set by the orchestrator, not the model), worker node with
  per-attempt `asyncio.timeout` and failure capture, scheduler node with Send fan-out,
  `ancestors()` helper, end-to-end graph tests, ADR 0002.
- 2026-12-07: judge node (`JudgeOutput` from the model, `JudgeVerdict` stamped with task id and
  attempt, concurrent reviews under `ORCH_JUDGE_TIMEOUT_SECONDS`, `ReviewFailure` keeps the
  result as unreviewed), `verdicts` reducer, scheduler retry policy using
  `ORCH_MAX_TASK_RETRIES` for both failed attempts and rejected results, revise feedback in the
  next worker prompt, `unreviewed` in `run_finished`, `worker_script_key` renamed
  `task_script_key`, ADR 0003.
- 2026-12-08: synthesizer node (`SynthesisOutput` from the model, `FinalReport` with a computed
  outcome, machine-built unresolved issues the model cannot drop, contributions naming
  non-accepted tasks rejected, timeout `ORCH_SYNTHESIZER_TIMEOUT_SECONDS`, failures as an
  issue), graph routes scheduler -> synthesizer -> END, `ListingSynthesizer` test double,
  README example updated and run, ADR 0004.

- 2026-12-09: failure demo (`orchestrator.demo`): fixed four-task plan from keyed
  ScriptedModels with explicit settings (env ignored), timeline rendered from the trace with
  status transitions, failure causes, detection, retry decisions and verdicts, then the
  FinalReport; `attempt_failed` and `review_failed` trace events now carry the failure
  message; README "Failure demo" section with the real output.

- 2026-12-10: OpenAI-compatible provider (`OpenAICompatibleModel`, `build_model`), new `ORCH_MODEL_*`
  settings with validation (model name required for the provider, absolute http(s) base URL),
  `ProviderRequestError` / `ProviderUnavailableError`, 58 new tests over `httpx.MockTransport`
  including a planner re-ask and a full graph run through the provider, README "Using a real
  model", ADR 0005.

- 2026-12-11: planner reassignment: `reassign` node (scheduler still decides once per superstep and
  routes to it when an abandoned task has no reassignment record), `ORCH_MAX_REASSIGNMENTS`
  (default 1, 0-5, 0 disables) counted per lineage, validation (new id, no dependency on an
  abandoned task, `find_plan_issues` on the new plan), dependants' `depends_on` / `context_keys`
  re-pointed, `task_reassigned` / `reassignment_failed` trace events, `FinalReport.reassignments`;
  an abandoned task with an accepted replacement is no longer an unresolved issue. Demo: `prices`
  is reassigned to `quotes`, `compare` now runs, outcome `complete`. 24 new tests, ADR 0006.

- 2026-12-14: run trace export (`orchestrator.tracing.export`: `RunTrace` mirroring the state, a
  test that fails when a state key is missing from it, sorted-key UTF-8 JSON with LF endings,
  version checked before any other validation, no paths / settings / environment in the file),
  `python -m orchestrator.demo --trace-out PATH`, `render_mermaid` and `docs/graph.md` (generated
  mermaid block plus hand-written node and edge notes, sync test tolerant of CRLF checkouts),
  README "Run trace" section, 52 new tests, ADR 0007.

- 2026-12-15: `run` command (`cli.py`, `__main__.py`) with a `GET /models` check, exit codes and
  `--trace-out`; `run_objective` / `GraphRun` keep the state when the step limit stops a run
  (previously lost with `GraphRecursionError`); `render_timeline` moved to `timeline.py` and now
  explains rejected plans (`plan_rejected` events carry the failure message); output survives
  consoles that cannot encode the model's text. 25 new tests, ADR 0008.

- 2026-12-16: structured logging (`observability.py`): run id, node, task id and attempt on every log
  line through a context variable set by the nodes, so provider retry warnings name their task;
  `run --log-format json`; `run_id` in the state and the run trace (schema version 2); the `run`
  command's logging no longer depends on the host's root logger. 14 new tests, ADR 0009.

- 2026-12-17: GitHub Actions CI (ruff, ruff format, mypy, pytest on Ubuntu with Python 3.12 and 3.14)
  and `.gitattributes` `eol=lf`; first run green. Worker tools (`orchestrator/tools/`): `Tool`,
  `ToolRegistry`, `calculator`; `WorkerTurn` / `ToolCall` schemas; bounded tool loop in the worker
  with refusals, argument errors and tool errors fed back; planner lists the tools and rejects
  unknown ones (`unknown_tool`); `ORCH_MAX_TOOL_CALLS`; `run` uses the default registry; timeline
  lines for tool calls. 76 new tests, ADR 0010.

- 2026-12-17 (session 12): the failure demo runs with `default_tools()`. The made-up `search` /
  `price_feed` tool names are gone from the plan and the `quotes` replacement (they were never
  executed, and the planner now rejects unregistered tools). New `budget` task (`calculator`,
  depends on `figures`): its keyed script asks for `search` (refused, `not_allowed`, reported back
  to the model), then calls the calculator (`27500 * (100 - 50) / 100` -> 13750.0), then returns
  the price after subsidy; the judge accepts it and the synthesis lists it. Trace grows from 46 to
  52 events. `tests/test_demo.py` updated (event sequence, timeline lines, statuses, final report,
  trace file) plus 2 new tests (plan names only registered tools; budget's tool events in detail).
  README demo output and run-trace excerpt replaced with a real run.

- 2026-12-18 (session 14): `Dockerfile` (Python 3.12 slim, user id 10001, package only, demo as the
  default command) and an allow-list `.dockerignore`; CI job `Docker image` builds it, runs the demo
  without network and checks `outcome:  complete`, and checks that `run` exits 2 without a model.

- 2026-12-19 (session 15): `ORCH_PLANNER_TIMEOUT_SECONDS` (default 60) bounds each planner call. A
  late plan is a `PlannerFailure` of the new kind `timeout`, uses one planner attempt and is asked
  again unchanged; a late replacement is `reassignment_failed` (`timeout: no replacement within Ns`).
  A `TimeoutError` raised by the provider itself stays an `exception`. Run trace schema version 3
  (new enum value). Every model call in the graph now has a deadline. 9 new test cases.

- 2026-12-19 (session 16): second offline tool, `date_calculator`, in `default_tools()` (so `run` offers
  it and the planner may name it). Strict `YYYY-MM-DD` input, month ends clamped, results outside the
  years 1-9999 refused. A worker uses both tools in one attempt, and is refused the one its task does
  not list. 34 new test cases; ADR 0010, section 6. The failure demo is unchanged.

- 2026-12-20 (session 17): `run` keeps its state on Ctrl+C: timeline up to the last completed step, trace
  written, exit code 130. `run_objective(on_step=...)` hands out the state after each step and lets the
  cancellation through; `GraphRun.finished` became `GraphRun.stopped` (`step_limit` / `interrupted` /
  `None`), which the run trace records (schema version 4). 9 new test cases, with a real SIGINT raised
  in each kind of model call; ADR 0008, section 6.
- 2026-12-20 (session 18): progress lines in `run` (`render_step` in `timeline.py`): one per completed graph
  step on stderr, only when it is a terminal and without `--verbose` or `--log-format json`.
  `run_objective(on_step=...)` no longer reports LangGraph's echo of the input as a step. `demo_graph()`
  split out of `run_demo`. 6 new test cases; ADR 0008, section 7.
- 2026-12-21 (session 19): `strip_reasoning` in `providers/openai_compatible.py` removes one closed
  `<think>...</think>` block at the very start of a reply before the code fence and the JSON are read
  (local reasoning models send one). An unclosed block, or one after other text, stays invalid output
  and is retried. 7 new test cases; ADR 0005 limitation updated.
- 2026-12-21 (session 20): one `httpx.AsyncClient` per `OpenAICompatibleModel`, created on the first call
  and shared by every call (parallel workers included); `aclose()` and `async with` close it, twice is
  safe, and a closed model opens a new client on its next call. The server check passes its 10-second
  timeout per request. `run` closes the client on every way out (complete, failed, step limit, Ctrl+C in
  the check or the run, server down). README example closes the model. 10 new test cases; ADR 0005,
  decision 1 updated.
- 2026-12-22 (session 21): SIGTERM handled like Ctrl+C in `run` on POSIX (`_cancel_on_sigterm` in
  `cli.py`: `loop.add_signal_handler` cancels the run task, the cancellation becomes
  `_TerminatedError`, the handler is removed when the loop ends). The run prints its timeline, writes
  the trace with `stopped: interrupted` and exits with 143; before the run starts it exits with 143
  and writes nothing. Unchanged on Windows (no SIGTERM delivery to an event loop). 6 new test cases,
  5 of them POSIX-only (in-process and a real `python -m orchestrator run` subprocess), so they run
  only in CI on Ubuntu. README (`docker stop`), ADR 0008, section 8.

- 2026-12-22 (session 22): a failed synthesis is asked again, up to `ORCH_SYNTHESIZER_MAX_ATTEMPTS`
  calls (default 2, 1-5), each under its own timeout. Unusable output goes back with the reasons; after
  an exception or a timeout the same request is repeated. Every failed attempt is a `synthesis_failed`
  trace event with a timeline line; a recovered one is not an unresolved issue. After the last attempt
  the old fallback applies (no summary, outcome `partial`). 8 new test cases; ADR 0004 addendum. Not in
  the failure demo, whose story is about workers.

## Remaining tasks

- A live run against Ollama (or any OpenAI-compatible server) once one is available here.
- More tools (side-effect tools need an idempotency rule first).

- 2026-12-23 (session 23): a failed review is asked again, up to `ORCH_JUDGE_MAX_ATTEMPTS` calls per
  result (default 2, 1-5), each under its own timeout, without delaying the other reviews. An invalid
  verdict goes back with the reasons; after an exception or a timeout the same request is repeated. Each
  failed call is a trace event with a `review_attempt` number (`review_attempt_failed`, or
  `review_failed` for the last) and a timeline line. Only a review whose attempts all fail leaves a
  `ReviewFailure` and an unreviewed result. 8 new test cases; ADR 0003 addendum.

- 2026-12-28 (session 24): an unusable replacement task is asked again in the `reassign` node, up to
  `ORCH_PLANNER_MAX_ATTEMPTS` calls per abandoned task, each under its own timeout. A reply that is not a
  valid `Task` or does not fit the plan goes back with the reasons; after an exception or a timeout the
  same request is repeated. `ORCH_MAX_REASSIGNMENTS` still counts replacements, not calls. Failed calls are
  `reassignment_attempt_failed` trace events, the last one `reassignment_failed`, both with a
  `planner_attempt` number and a timeline line. 6 new test cases; ADR 0006 addendum.

- 2026-12-28 (session 25): replacement tasks are checked against the tool registry. The `reassign`
  request lists the tools like the planner's, and a replacement naming an unknown one is an
  `invalid_replacement` that goes back with the reasons, together with any other problem of the reply.
  Before, its worker silently ran without the tool. Without a registry nothing is checked. 3 new test
  cases; ADR 0010 addendum.

- 2026-12-29 (session 26): second demo scenario, `python -m orchestrator.demo --scenario unrecovered`:
  `prices` is abandoned, its replacement is refused once for an unregistered tool and corrected, then fails
  too (one exception, two rejected results), the budget is spent, `compare` stays blocked and the report
  ends `partial`. The scripts of both scenarios moved to `demo_scenarios.py`. The README blocks of both are
  compared with the real output, and CI runs both in the image. 7 new test cases; ADR 0006 addendum.

- 2026-12-29 (session 27): `python -m orchestrator show RUN.json` prints a saved run trace as the timeline and
  final report of the run. `tracing.restore_state` is the inverse of `build_run_trace`. A run that stopped
  early gets a note on stderr; a missing, damaged, edited or newer file is one line and exit code 2. 7 new test
  cases; ADR 0007 addendum.

- 2026-12-30 (session 28): release preparation, no tag. README: quick start and a plain statement of what has never
  run on a real model at the top, the module list moved below the run trace. New `CHANGELOG.md` with what works, what
  is unverified and the known limits. `tests/test_documentation.py` (6 test cases): `.env.example` names every
  setting with its real default, the "Running a plan" example prints what its comments say, links and section
  anchors exist, and the version is the same in `pyproject.toml` and the package.

- 2026-12-30 (session 29): `tests/test_end_to_end.py`: `run` and `show` as two processes over real HTTP against a
  scripted server. One task fails twice (HTTP 500, then a reply that is not JSON) and is abandoned, the planner's first
  replacement is refused and corrected, the judge sends its result back once, and the run ends `complete`. The same
  server with `ORCH_MAX_REASSIGNMENTS=0` ends `partial` with exit code 1. `show` prints both runs as `run` did. The
  tests' HTTP servers now share one helper (`tests/fake_server.py`, `serve`). 2 new test cases, no change in `src`.

- 2027-01-01 (session 30): `docs/architecture.md`: the state keys with who writes them and how they merge, the statuses of a
  task as a diagram, the demo's `prices` task through all 20 steps of its run, what bounds every loop, and the modules
  with what they use. `tests/test_architecture.py` (5 test cases) compares the module table with the imports, the keys
  with `OrchestratorState`, the diagram with `TaskStatus`, the settings named, and every row of the walkthrough with a
  real demo run. Linked from the README. No change in `src`.

- 2027-01-02 (session 31): `constraints.txt` with the exact version of every installed package, direct or not. CI and
  the README install with it, and CI fails if a package is installed that the file does not pin. The versions are
  those of the green CI runs of 2027-01-01 (the same on Python 3.12 and 3.14), then checked on Windows in a new
  environment. `tests/test_constraints.py` (4 test cases): every direct dependency has a pin within its range,
  and no documented install leaves the file out. No change in `src`. The image installs with the same
  file; it was not built locally (Docker Desktop off), CI builds it.

## Definition of done, checked on 2026-12-30, updated 2027-01-02

| # | Point | State |
|---|---|---|
| 1 | Working end-to-end implementation | Met with scripted models and a scripted HTTP server; **open** for a real model |
| 2 | Documented architecture | Met (`docs/architecture.md` and `docs/graph.md`, both kept in sync by tests, ADRs 0001-0010) |
| 3 | Reproducible setup | Met (README, Docker image built in CI, pinned versions in `constraints.txt`) |
| 4 | Automated tests of critical functions | Met (see Test status) |
| 5 | Error handling and logging | Met (failures as data, text and JSON logs) |
| 6 | Runnable demonstration | Met (two scenarios, output compared with the README) |
| 7 | Limits and trade-offs documented | Met (`CHANGELOG.md`, this file, ADRs) |
| 8 | Complete README with examples | Met; the Python example is now run by a test |
| 9 | No placeholders for advertised functions | Met (no TODO, stub or fake provider in `src`) |
| 10 | Stable versioned release | **Open**: version 0.1.0, no tag (needs the owner's sign-off); no LICENSE file (the owner's choice) |

## Known bugs and limitations

- `show` reads only the current `schema_version`, like `load_run_trace`, and cannot tell Ctrl+C from SIGTERM.

- The demo exits 0 for a `partial` run too, because the run ended with a report; read the outcome line.
- Run trace: events are exported in state order (parallel workers' events are grouped per worker,
  not sorted by timestamp); `results` and `verdicts` hold the latest attempt only (earlier ones are
  in `trace` and `task_failures`); failure messages are verbatim exception text, so with a real
  provider they could name an endpoint;
  the loader validates fields but not reducer invariants. No migration code: any layout change
  bumps `schema_version`.
- `docs/graph.md` shows the `Send` fan-out as one dotted edge to a single `worker` node; a
  LangGraph upgrade that changes Mermaid output fails the sync test until the doc is regenerated.

- When every attempt at a replacement fails, the task stays abandoned (`reassignment_failed`). Replacements
  are written one after the other, so the node can take `ORCH_PLANNER_TIMEOUT_SECONDS` x
  `ORCH_PLANNER_MAX_ATTEMPTS` per abandoned task. Each reassignment costs 2 extra graph steps. ADRs 0002/0003 still describe abandonment as final (kept as historical records).
- When every review attempt fails, the review fails open (result kept, flagged `unreviewed`). The judge
  step can take `ORCH_JUDGE_TIMEOUT_SECONDS` x `ORCH_JUDGE_MAX_ATTEMPTS`.
  Unreviewed results are not used by the synthesizer; they are listed as unresolved.
- When every synthesis attempt fails, the report has no summary (outcome `partial`). Synthesis can take
  `ORCH_SYNTHESIZER_TIMEOUT_SECONDS` x `ORCH_SYNTHESIZER_MAX_ATTEMPTS`.
- The synthesizer does not resolve conflicts between results; the model can only report them
  as limitations.
- Blocked tasks stay `pending` in `task_status`; they are reported only in the `run_finished`
  trace event.
- Each dependency layer and each retry round costs three graph steps (scheduler, worker, judge),
  plus planner and synthesizer once, so `ORCH_MAX_GRAPH_STEPS=50` allows ~15 rounds; hitting it
  ends the run without synthesis (`run_objective` keeps the state, plain `graph.ainvoke` raises).
- Progress lines in `run` are per graph step, so nothing says which of several parallel workers are done;
  with stderr redirected only `--verbose` shows progress. After Ctrl+C the results of the step in
  progress are lost, including those of parallel workers that had finished. SIGTERM is handled the same
  way on Linux and macOS only; on Windows it still ends the process without a timeline or trace. The
  SIGTERM tests cannot run on the Windows development machine; CI on Ubuntu is their only run.
- Tools run only when the graph is built with a registry (`run` and the demo pass the
  calculator). ADR 0010 still says the demo runs without a registry (kept as a historical
  record). The demo's tool loop is scripted, so it shows the loop and the timeline, not how a
  model uses the tool. A replacement task that names an unknown tool on every try leaves its task
  abandoned. The judge sees
  the final output, not the tool transcript. Tool results go into the trace verbatim (cut at 500
  characters). The `WorkerTurn` format has never met a real model.
- CI installs `constraints.txt` only, so a new release of a dependency that breaks something is noticed when the
  file is refreshed, not before. The build backend (hatchling) is not pinned, and the pins carry no hashes.
- The base image is the moving tag `python:3.12-slim`. On Linux a mounted trace folder must be writable for user id 10001.
- `task_script_key` relies on the first line of worker and judge prompts (`Task id: <id>`).
- The OpenAI-compatible provider has never been run against a live server (no Ollama or API key
  on this PC). Whether Ollama accepts `response_format: json_schema` is unverified; fall back with
  `ORCH_MODEL_RESPONSE_FORMAT=json_object`.
- Planning can take `ORCH_PLANNER_TIMEOUT_SECONDS` x `ORCH_PLANNER_MAX_ATTEMPTS`. The default planner
  timeout (60 s) equals the default HTTP request timeout, so a request that uses all of it leaves no
  time for a transport retry. The defaults (30 s for workers and judge, 60 s for planner and
  synthesizer) are likely too short for a local CPU model.
- Only one leading, closed `<think>` block is removed; a model that streams reasoning without the tags, or
  puts prose between the block and the JSON, still fails validation and is retried.
- The shared HTTP client must be closed before its event loop ends; code that builds a model with
  `build_model` itself has to call `aclose()` (the `StructuredModel` protocol has no `aclose`).
- Log lines get their context while they are formatted, so a `QueueHandler` in a host application
  would lose it. Argparse errors stay plain text with `--log-format json`.
- langsmith (pulled in by langchain-core) emits a DeprecationWarning on Python 3.14; it is
  filtered by message in pytest config.

## Test status

2027-01-02 (session 31): `pytest` 551 passed and 5 skipped (SIGTERM on Windows; CI runs them), run as parallel
parts; ruff, ruff format, mypy (34 source files) clean, all on the versions in `constraints.txt`. No live model run.

2027-01-01 (session 30): `pytest` 547 passed and 5 skipped (SIGTERM on Windows; CI runs them), run as two
parallel parts; ruff, ruff format, mypy (34 source files) clean. No live model run.

2026-12-30 (session 29): `pytest` 541 passed and 5 skipped (SIGTERM on Windows; CI runs them), run as parallel
parts; ruff, ruff format, mypy (34 source files) clean. No live model run.

2026-12-30 (session 28): `pytest` 539 passed and 5 skipped (SIGTERM on Windows; CI runs them), run as parallel
parts; ruff, ruff format, mypy (34 source files) clean. No live model run.

2026-12-29 (session 27): `pytest` 533 passed, 5 skipped (SIGTERM tests, POSIX-only), run as two parallel
parts, `ruff check`, `ruff format --check`, `mypy src` (34 source files) clean; `show` run by hand on a
saved `unrecovered` demo gives the demo's own output. Docker image not rebuilt locally (Docker Desktop not
running); CI builds it on push. No live model run.

2026-12-29 (session 26): `pytest` 526 passed, 5 skipped (SIGTERM tests, POSIX-only), run as two parallel
parts, `ruff check`, `ruff format --check`, `mypy src` (34 source files) clean; `python -m
orchestrator.demo` ends `complete`, with `--scenario unrecovered` `partial`. Docker image not rebuilt
locally (Docker Desktop not running); CI builds it on push. No live model run.

2026-12-28 (session 25): `pytest` 519 passed, 5 skipped (SIGTERM tests, POSIX-only), run as two parallel
parts, `ruff check`, `ruff format --check`, `mypy src` (33 source files) clean; `python -m
orchestrator.demo` ends `complete` and the graph doc is up to date. Docker image not rebuilt locally
(Docker Desktop not running); CI builds it on push. No live model run.

2026-12-28 (session 24): `pytest` 516 passed, 5 skipped (SIGTERM tests, POSIX-only), run as four parallel
parts, `ruff check`, `ruff format --check`, `mypy src` (33 source files) clean; `python -m
orchestrator.demo` ends `complete`. Docker image not rebuilt locally (Docker Desktop not running); CI
builds it on push. No live model run.

2026-12-23 (session 23): `pytest` 510 passed, 5 skipped (SIGTERM tests, POSIX-only), `ruff check`, `ruff
format --check`, `mypy src` (33 source files) clean; `python -m orchestrator.demo` ends `complete`.
Docker image not rebuilt locally (Docker Desktop not running); CI builds it on push. No live model run.

2026-12-22 (session 22): `pytest` 502 passed, 5 skipped (SIGTERM tests, POSIX-only), `ruff check`, `ruff
format --check`, `mypy src` (33 source files) clean; `python -m orchestrator.demo` ends `complete`.
Docker image not rebuilt locally (Docker Desktop not running); CI builds it on push. No live model run.

2026-12-22 (session 21): `pytest` 494 passed, 5 skipped (the new SIGTERM tests, POSIX-only), `ruff
check`, `ruff format --check`, `mypy src` (33 source files) clean. Docker image not rebuilt locally
(Docker Desktop not running); CI builds it on push. No live model run.

2026-12-21 (session 20): `pytest` 494 passed, `ruff check`, `ruff format --check`, `mypy src` (33
source files) clean. Docker image not rebuilt locally (Docker Desktop not running); CI builds it on
push. No live model run.

2026-12-21 (session 19): `pytest` 484 passed, `ruff check`, `ruff format --check`, `mypy src` (33
source files) clean. Docker image not rebuilt locally (Docker Desktop not running); CI builds it on
push. No live model run.

2026-12-20 (session 18): `pytest` 479 passed, `ruff check`, `ruff format --check`, `mypy src` (33
source files) clean. Docker image not rebuilt locally (Docker Desktop not running); CI builds it on
push. No live model run.

2026-12-20 (session 17): `pytest` 473 passed, `ruff check`, `ruff format --check`, `mypy src` (33
source files) clean; `python -m orchestrator.demo --trace-out` ends `complete`. Docker image not
rebuilt locally (Docker Desktop not running); CI builds it on push. No live model run.

2026-12-19 (session 16): `pytest` 464 passed, `ruff check`, `ruff format --check`, `mypy src` (33
source files) clean; `python -m orchestrator.demo` ends `complete`. Docker image not rebuilt locally
(Docker Desktop not running); CI builds it on push. No live model run.

2026-12-19 (session 15): `pytest` 430 passed, `ruff check`, `ruff format --check`, `mypy src` (32
source files) clean; `python -m orchestrator.demo` ends `complete`; graph doc up to date. The Docker
image was not rebuilt locally (Docker Desktop was not running); CI builds it on push. No live model
run.

2026-12-18 (session 14): `pytest` 421 passed, `ruff check`, `ruff format --check`, `mypy src` (32
source files) clean; no Python code changed. Image built locally (284 MB): the demo prints the same
output as on the host with `--network none`; `run` without a model exits 2; `run` against the
scripted test server on the host (`host.docker.internal`) ends `complete` and writes its trace to a
mounted folder. No live model run.

2026-12-18 (session 13): the demo-tools change (written in the 2026-12-17 evening session, which
ended before committing; reviewed, re-checked and committed on 2026-12-18) with two README fixes (a
local temp path removed from the demo output, line wrapping). `pytest` 421 passed, `ruff check`,
`ruff format --check`, `mypy src` (32 source files) clean, `python -m orchestrator.demo` exits 0 and
its timeline matches the README line for line.

2026-12-17 (session 12): `pytest` 421 passed locally (Windows, Python 3.14); `ruff check`,
`ruff format --check`, `mypy src` (strict, 32 source files) clean; `python -m orchestrator.demo`
exits 0 and its output is the README's. Not yet run in CI (uncommitted).

2026-12-17: `pytest` 419 passed locally (Windows, Python 3.14); `ruff check`, `ruff format --check`,
`mypy src` (strict, 32 source files) clean; `python -m orchestrator.demo` exits 0. CI on GitHub
(Ubuntu, Python 3.12 and 3.14) passed on the CI commit; this session's result for the tools commit is
in ENGINEERING_ROADMAP.md. No live provider run (no model server or key on this PC).

2026-12-16: `pytest` 343 passed; `ruff check`, `ruff format --check`, `mypy src` (strict, 29 source
files) clean; `python -m orchestrator.demo --trace-out` exits 0 and the graph doc is up to date. No
live provider run (no model server or key on this PC).

2026-12-15: `pytest` 329 passed, including one that runs `python -m orchestrator run` as a process
against a scripted HTTP server on localhost; `ruff check`, `ruff format --check`, `mypy src` (strict,
28 source files) clean; `python -m orchestrator.demo` exits 0 and
`python -m orchestrator.tracing.graph_doc` reports the doc up to date. No live provider run (no
model server or key on this PC).

2026-12-14: `pytest` 304 passed; `ruff check`, `ruff format --check`, `mypy src` (strict, 25
source files) clean; `python -m orchestrator.demo` exits 0 with and without `--trace-out`;
`python -m orchestrator.tracing.graph_doc` reports the doc up to date. No live provider run (no
model server or key on this PC).

2026-12-11: `pytest` 252 passed; `ruff check`, `ruff format --check`, `mypy src` (strict, 22
source files) clean; `python -m orchestrator.demo` exits 0 (outcome complete, one reassignment).
No live provider run (none available).

2026-12-10: `pytest` 228 passed; `ruff check`, `ruff format --check`, `mypy src` (strict, 21
source files) clean; `python -m orchestrator.demo` exits 0. No live provider run (none available).

2026-12-09: `pytest` 170 passed (run twice); `ruff check`, `ruff format --check`, `mypy src`
(strict, 19 source files) clean; `python -m orchestrator.demo` exits 0.

2026-12-08: `pytest` 161 passed; `ruff check`, `ruff format --check`, `mypy src` (strict, 18
source files) clean. The README example was run and prints what its comments claim.

2026-12-07: `pytest` 143 passed; `ruff check`, `ruff format --check`, `mypy src` (strict, 16
source files) clean. The README example was run and prints what it claims.

2026-12-04: `pytest` 118 passed (run twice, no flakes; includes a barrier test proving three
workers are in flight at once); `ruff check`, `ruff format --check`, `mypy src` (strict, 14
source files) clean.

2026-12-03: `pytest` 78 passed; `ruff check`, `ruff format --check`, `mypy src` (strict) clean.
langgraph 1.2.25, langchain-core 1.8.5, Python 3.14 on Windows 11.

## Important architectural decisions

- ADR 0001: TypedDict state with explicit reducers; async provider protocol so worker timeouts
  can cancel model calls; separate PlannerFailure model; planner never repairs plans itself.
- ADR 0002: a separate scheduler node (plain edges) decides dispatch once per superstep;
  a conditional edge on the worker would run per worker and could miss or duplicate tasks.
  `asyncio.timeout` instead of `wait_for` so a provider-raised TimeoutError is classified as
  an exception, not a timeout.
- ADR 0003: the judge is its own node after each worker step and only records verdicts; the
  scheduler owns one retry policy for failures and rejections; `revise` carries feedback,
  `retry` does not; a failed review keeps the result and flags it unreviewed.
- ADR 0004: one synthesizer node at the end; only accepted results are synthesized; the
  orchestrator owns the unresolved-issue list and computes the outcome; a failed synthesis is an
  issue, not an exception.
- ADR 0005: one OpenAI-compatible HTTP provider (Ollama is the real-run target); schema in the
  system prompt plus a configurable `response_format`, no automatic format fallback; the provider
  never re-asks (nodes own re-asks and retries); only transport-level failures are retried.
- ADR 0006: a dedicated `reassign` node (the scheduler decides, the node calls the planner model);
  no dispatch in the pass that routes to it, so the judge always reviews before the next decision;
  no re-ask of an unusable replacement; budget per lineage, at most one record per abandoned task.
- ADR 0007: `RunTrace` mirrors the state and reuses the schema models; one integer schema version,
  no migrations; the trace flag belongs to the demo, not to `ORCH_*` settings; the graph diagram is
  generated and a test compares it with the committed doc instead of rewriting it.
- ADR 0008: the server is checked once before a run and never retried there; a model missing from
  `/models` is a warning; exit 0 only for `complete`; a step-limited or interrupted run keeps its state.
- ADR 0010: tools are opt-in per graph; one attempt is a bounded loop of `WorkerTurn` replies under
  the attempt timeout; refused calls count against `ORCH_MAX_TOOL_CALLS`; tool problems are data
  for the model, not attempt failures; the planner must stay inside the registry.
- ADR 0009: log context lives in a context variable set by the nodes, not in provider arguments; the
  run id is part of the state so that the trace can mirror it.
- langchain-core is declared as a direct dependency because `graph.py` imports `RunnableConfig`.

## Recommended next tasks

1. A live run against Ollama once it is installed with a model pulled (user action), with timeouts
   suited to a local CPU model; it would be the first test of the `WorkerTurn` format on a model.
2. The version bump and tag, once the owner agrees (see the exact next step).

## Exact next step

If Ollama is available: a live run of `run` with timeouts for a local CPU model, first with `json_schema`, then
`json_object`; record what the planner, workers and judge got wrong, and fix the defaults it shows to be wrong.
Without it no feature is missing for 1.0, so do not add one for the sake of it. The pinned versions, the
last gap that needed neither a model nor the owner, were added on 2027-01-02 (session 31).
For the release itself, set the version to 1.0.0 in `pyproject.toml` and `orchestrator/__init__.py`, date the
`CHANGELOG.md` entry, and tag, all only after the owner's sign-off.

(Done on 2027-01-01, session 30, the previous exact next step: `docs/architecture.md`.)

(Done on 2026-12-30, session 29, the earlier exact next step: the end-to-end run with a reassigned worker.)

(Done on 2026-12-30, session 28: release preparation without a tag.)

(Done on 2026-12-29, session 27, the previous exact next step: `show RUN.json`.)
