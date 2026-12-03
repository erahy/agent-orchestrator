# Project Status: agent-orchestrator

Last updated: 2026-12-03 (session 1)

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
  graph.py         build_graph(): START -> planner -> END; run_config() sets recursion_limit
  planning/
    dependencies.py  validate_plan, topological layers, ready set, blocked-by-abandoned
    planner.py       planner node: generate -> schema + dependency validation -> bounded re-ask
  providers/
    base.py        StructuredModel protocol (async), InvalidModelOutputError
    scripted.py    ScriptedModel: deterministic replay for tests and demo mode (not an LLM)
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
| 5 | Parallel worker execution | Not started |
| 6 | Structured outputs | Partial (schemas + validated provider output) |
| 7 | Judge node | Not started (JudgeVerdict schema only) |
| 8 | Conditional graph routing | Not started |
| 9 | Retry and recovery mechanisms | Partial (planner re-ask only) |
| 10 | Deterministic failure simulation | Partial (ScriptedModel can script invalid output and exceptions) |
| 11 | Execution tracing | Partial (TraceEvent list in state; no export) |
| 12 | Graph visualization | Not started (Mermaid render confirmed possible) |
| 13 | Integration and end-to-end tests | Not started |
| 14 | Documentation and deployment | Partial (README, ADR 0001; no Docker) |

Delivery schedule position: Week 1 (Foundations, Dec 3–9). On track.

## Completed tasks

- 2026-12-03: tooling (hatchling, ruff, mypy strict, pytest), settings, domain schema, graph
  state with reducers (verified with a real 4-way Send fan-out test), dependency validation
  and scheduling helpers, StructuredModel protocol, ScriptedModel, planner node with bounded
  re-ask, minimal compiled graph.

## Remaining tasks

- Worker node + Send fan-out of ready tasks, scoped context, per-attempt timeout.
- Judge node and conditional routing (accept / revise / retry / abandon).
- Retry budget, reassignment through the planner, blocked-task reporting.
- Synthesizer node.
- Deterministic failure demo (fail, timeout, invalid output), trace export, graph visualization.
- Real vendor provider(s) behind StructuredModel.
- Structured logging, end-to-end tests, Docker.

## Known bugs and limitations

- `ORCH_MAX_TASK_RETRIES` and `ORCH_WORKER_TIMEOUT_SECONDS` are validated but not used yet.
- `model_provider` accepts only `"scripted"` until a real provider exists.
- Judge verdicts are not stored in state yet.
- Logging is plain stdlib logging, not structured.
- `ScriptedModel` replays in call order, which is nondeterministic once workers run in
  parallel; it needs per-task scripts or one instance per worker before the demo mode.
- langsmith (pulled in by langchain-core) emits a DeprecationWarning on Python 3.14; it is
  filtered by message in pytest config.

## Test status

2026-12-03: `pytest` 78 passed; `ruff check`, `ruff format --check`, `mypy src` (strict) clean.
langgraph 1.2.25, langchain-core 1.8.5, Python 3.14 on Windows 11.

## Important architectural decisions

- ADR 0001: TypedDict state with explicit reducers; async provider protocol so worker timeouts
  can cancel model calls; separate PlannerFailure model; planner never repairs plans itself.
- langchain-core is declared as a direct dependency because `graph.py` imports `RunnableConfig`.

## Recommended next tasks

1. Parallel worker execution with Send fan-out and per-attempt timeout.
2. Make ScriptedModel deterministic under concurrency (scripts keyed by task id).
3. Judge node and conditional routing.

## Exact next step

Add `orchestrator/workers/`: a worker node that receives one task's payload (task, allowed
tools, only the upstream results named in its context keys), a router that dispatches
`ready_tasks()` via `Send` after the planner and after each superstep, and a wrapper that runs
each attempt under `asyncio.wait_for(worker_timeout_seconds)` and turns exceptions, timeouts
and invalid output into `TaskFailure` entries. Key ScriptedModel scripts by task id first.
