# Project Status: agent-orchestrator

Last updated: 2026-12-09 (session 5)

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
  config.py        OrchestratorSettings (ORCH_* env vars, frozen, range-checked)
  schema.py        Task, Plan, TaskStatus, WorkerOutput/WorkerResult, TaskFailure,
                   PlannerFailure, JudgeOutput/JudgeVerdict, ReviewFailure, TraceEvent
                   (Pydantic, frozen, extra fields rejected)
  state.py         OrchestratorState TypedDict with reducers for parallel writes
  demo.py          python -m orchestrator.demo: scripted four-task failure run, run_demo(),
                   render_timeline(state) (plain text from the trace + FinalReport)
  graph.py         build_graph(): START -> planner -> scheduler -(Send per ready task)-> worker
                   -> judge -> scheduler ... -> synthesizer -> END; run_config() sets
                   recursion_limit
  planning/
    dependencies.py  validate_plan, topological layers, ready set, blocked-by-abandoned
    planner.py       planner node: generate -> schema + dependency validation -> bounded re-ask
  workers/
    worker.py        worker node: one attempt of one task under asyncio.timeout; exceptions,
                     timeouts and invalid output become TaskFailure entries (never raised)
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
  providers/
    base.py        StructuredModel protocol (async), InvalidModelOutputError
    scripted.py    ScriptedModel: deterministic replay for tests and demo mode (not an LLM);
                   call-order mode (planner) and keyed mode (one script per task id), Delayed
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
| 7 | Judge node | Done (concurrent reviews, per-review timeout, review failures kept as data) |
| 8 | Conditional graph routing | Done (accept / revise / retry / abandon in the scheduler; scheduler -> synthesizer when nothing is ready) |
| 9 | Retry and recovery mechanisms | Partial (planner re-ask; bounded task retries for failures and rejections; no planner reassignment) |
| 10 | Deterministic failure simulation | Done (`python -m orchestrator.demo`: exception, timeout, invalid output, revise, abandon, blocked) |
| 11 | Execution tracing | Partial (TraceEvent list in state with retry causes; no export) |
| 12 | Graph visualization | Not started (Mermaid render confirmed possible) |
| 13 | Integration and end-to-end tests | Partial (graph runs: layers, timeouts, parallelism, retry-then-success, revise with feedback, budget exhausted, judge failure, final report) |
| 14 | Documentation and deployment | Partial (README, ADRs 0001-0004; no Docker) |
| – | Final synthesizer (project requirement 5) | Done (ADR 0004) |

Delivery schedule position: Week 1 (Foundations, Dec 3–9). Ahead of plan: judge, retries and the
synthesizer were scheduled for Weeks 2–4. Still missing for the Definition of done: planner
reassignment, trace export, graph visualization, a real provider, Docker.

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

## Remaining tasks

- Reassignment of abandoned tasks through the planner.
- Trace export, graph visualization.
- Real vendor provider(s) behind StructuredModel.
- Structured logging, end-to-end tests, Docker.

## Known bugs and limitations

- Abandonment is final: there is no planner reassignment yet.
- A failed review fails open (result kept, flagged `unreviewed`); the judge is not re-asked.
  Unreviewed results are not used by the synthesizer; they are listed as unresolved.
- A failed synthesis is not re-asked; the report then has no summary (outcome `partial`).
- The synthesizer does not resolve conflicts between results; the model can only report them
  as limitations.
- Blocked tasks stay `pending` in `task_status`; they are reported only in the `run_finished`
  trace event.
- Each dependency layer and each retry round costs three graph steps (scheduler, worker, judge),
  plus planner and synthesizer once, so `ORCH_MAX_GRAPH_STEPS=50` allows ~15 rounds; hitting it
  raises `GraphRecursionError` and no final report is written.
- Tools are passed to workers as names in the prompt only; no tool is executed.
- `task_script_key` relies on the first line of worker and judge prompts (`Task id: <id>`).
- `model_provider` accepts only `"scripted"` until a real provider exists.
- Logging is plain stdlib logging, not structured.
- langsmith (pulled in by langchain-core) emits a DeprecationWarning on Python 3.14; it is
  filtered by message in pytest config.

## Test status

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
- langchain-core is declared as a direct dependency because `graph.py` imports `RunnableConfig`.

## Recommended next tasks

1. OpenAI-compatible provider behind `StructuredModel` (user decision 2026-12-09: OpenAI-compatible
   HTTP first, local Ollama at `http://localhost:11434/v1` as the target for real runs).
2. Planner reassignment of abandoned tasks (bounded), recorded in the trace and the report; then
   extend the demo so `prices` is reassigned.
3. Trace export (JSON) and a Mermaid graph rendering.

## Exact next step

Add `src/orchestrator/providers/openai_compatible.py`: an async `StructuredModel` that calls
`/chat/completions` with httpx, asks for JSON output (JSON schema of the requested Pydantic model
in the prompt, `response_format` when supported), validates the reply into the requested schema
and raises `InvalidModelOutputError` on bad output; bounded retries on 429/5xx/transport errors.
Base URL, model and optional `SecretStr` key from `ORCH_*` settings (no key needed for Ollama);
allow `model_provider="openai_compatible"`. Test with `httpx.MockTransport` only; a live run stays
blocked until Ollama with a pulled model is installed on this PC, and is reported as such.
