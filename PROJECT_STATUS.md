# Project Status: agent-orchestrator

Last updated: 2026-12-04 (session 2)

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
  schema.py        Task, Plan, TaskStatus, WorkerResult, TaskFailure, PlannerFailure,
                   JudgeVerdict, TraceEvent (Pydantic, frozen, extra fields rejected)
  state.py         OrchestratorState TypedDict with reducers for parallel writes
  graph.py         build_graph(): START -> planner -> scheduler -(Send per ready task)-> worker
                   -> scheduler ... -> END; run_config() sets recursion_limit
  planning/
    dependencies.py  validate_plan, topological layers, ready set, blocked-by-abandoned
    planner.py       planner node: generate -> schema + dependency validation -> bounded re-ask
  workers/
    worker.py        worker node: one attempt of one task under asyncio.timeout; exceptions,
                     timeouts and invalid output become TaskFailure entries (never raised)
    scheduler.py     scheduler node: abandons failed tasks, dispatches ready tasks, reports
                     blocked tasks in a run_finished trace event
  providers/
    base.py        StructuredModel protocol (async), InvalidModelOutputError
    scripted.py    ScriptedModel: deterministic replay for tests and demo mode (not an LLM);
                   call-order mode (planner) and keyed mode (one script per task id), Delayed
```

State reducers (ADR 0001): `results` merged by task id, highest attempt wins, conflicting
results for the same attempt raise; `task_status` dict overlay; failures and trace append-only;
`objective`/`plan` last value wins.

## Milestones

| # | Roadmap step | Status |
|---|---|---|
| 1 | Repository setup and architecture | Done |
| 2 | State schema | Done |
| 3 | Planner node | Done |
| 4 | Task dependency management | Done |
| 5 | Parallel worker execution | Done (Send fan-out, scoped context, per-attempt timeout) |
| 6 | Structured outputs | Done for planner and workers (WorkerOutput validated; judge pending) |
| 7 | Judge node | Not started (JudgeVerdict schema only) |
| 8 | Conditional graph routing | Not started |
| 9 | Retry and recovery mechanisms | Partial (planner re-ask; worker failures captured, not retried) |
| 10 | Deterministic failure simulation | Partial (keyed scripts: exception, timeout via Delayed, invalid output; no demo entry point) |
| 11 | Execution tracing | Partial (TraceEvent list in state; no export) |
| 12 | Graph visualization | Not started (Mermaid render confirmed possible) |
| 13 | Integration and end-to-end tests | Partial (graph runs: diamond layers, timeout blocking dependents, parallelism) |
| 14 | Documentation and deployment | Partial (README, ADRs 0001-0002; no Docker) |

Delivery schedule position: Week 1 (Foundations, Dec 3–9). On track.

## Completed tasks

- 2026-12-03: tooling (hatchling, ruff, mypy strict, pytest), settings, domain schema, graph
  state with reducers (verified with a real 4-way Send fan-out test), dependency validation
  and scheduling helpers, StructuredModel protocol, ScriptedModel, planner node with bounded
  re-ask, minimal compiled graph.
- 2026-12-04: keyed ScriptedModel (deterministic under concurrency), WorkerOutput schema
  (task id and attempt are set by the orchestrator, not the model), worker node with
  per-attempt `asyncio.timeout` and failure capture, scheduler node with Send fan-out,
  `ancestors()` helper, end-to-end graph tests, ADR 0002.

## Remaining tasks

- Judge node and conditional routing (accept / revise / retry / abandon).
- Retry budget, reassignment through the planner, blocked-task reporting.
- Synthesizer node.
- Deterministic failure demo (fail, timeout, invalid output), trace export, graph visualization.
- Real vendor provider(s) behind StructuredModel.
- Structured logging, end-to-end tests, Docker.

## Known bugs and limitations

- `ORCH_MAX_TASK_RETRIES` is validated but not used yet: a failed worker attempt is final
  (the scheduler abandons it).
- Blocked tasks stay `pending` in `task_status`; they are reported only in the `run_finished`
  trace event.
- Each dependency layer costs two graph steps, so `ORCH_MAX_GRAPH_STEPS=50` allows at most
  ~24 layers.
- Tools are passed to workers as names in the prompt only; no tool is executed.
- `worker_script_key` relies on the first line of the worker prompt (`Task id: <id>`).
- `model_provider` accepts only `"scripted"` until a real provider exists.
- Judge verdicts are not stored in state yet.
- Logging is plain stdlib logging, not structured.
- langsmith (pulled in by langchain-core) emits a DeprecationWarning on Python 3.14; it is
  filtered by message in pytest config.

## Test status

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
- langchain-core is declared as a direct dependency because `graph.py` imports `RunnableConfig`.

## Recommended next tasks

1. Judge node and conditional routing (accept / revise / retry / abandon).
2. Retry budget using `ORCH_MAX_TASK_RETRIES`, then reassignment through the planner.
3. Synthesizer node and a deterministic failure demo entry point.

## Exact next step

Add `orchestrator/judge/`: a judge node that runs after each worker superstep on the newly
succeeded results, asks the StructuredModel for a `JudgeVerdict` per result (accept / revise /
retry), stores verdicts in state (new reducer), and have the scheduler turn `retry` verdicts and
worker failures into `retrying` while attempts < `ORCH_MAX_TASK_RETRIES + 1`, else `abandoned`.
Cover retry-then-success and retry-exhausted runs with keyed ScriptedModel scripts.
