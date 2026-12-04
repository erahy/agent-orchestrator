# agent-orchestrator

Multi-agent orchestration on [LangGraph](https://github.com/langchain-ai/langgraph): a planner
breaks an objective into dependent tasks, workers run them in parallel, a judge checks each
result, failed work is retried within fixed bounds, and a synthesizer reports accepted outputs
alongside unresolved issues.

**Status: early.** The planner and parallel workers run end to end. There is no judge, no
retry and no synthesizer yet: a failed attempt is final, and the run ends with a trace event
listing what succeeded, what was abandoned and what was blocked. Everything marked *planned*
below is not implemented.

## What exists today

- **Domain schema** (`orchestrator.schema`): `Task`, `Plan`, `TaskStatus`, `WorkerOutput`,
  `WorkerResult`, `TaskFailure`, `PlannerFailure`, `JudgeVerdict`, `TraceEvent`. Pydantic v2, frozen, unknown
  fields rejected.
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
  whatever order they are scheduled in.
- **Planner node** (`orchestrator.planning.planner`): asks the model for a `Plan`, validates
  the schema and the dependency graph, records each rejected attempt as a `PlannerFailure`,
  and re-asks up to a configured limit. It never raises for bad output.
- **Workers** (`orchestrator.workers`): the scheduler node runs after the planner and after
  each worker superstep. It marks every ready task `running` and the graph fans them out with
  `Send`, one worker per task. A worker gets only its task (including the tool names it may
  use), its attempt number, and the results of its direct dependencies plus any ancestor named
  in its `context_keys`. Each attempt runs under `ORCH_WORKER_TIMEOUT_SECONDS`; a provider
  exception, a timeout or output that fails validation becomes a `TaskFailure` (kind, error
  type, message, attempt) and the task is marked `failed`, never crashing the run. Tool names
  are passed to the model in the prompt; no tool is executed yet.
- **Graph** (`orchestrator.graph`):
  `START -> planner -> scheduler -(Send)-> worker -> scheduler ... -> END`, run with a recursion
  limit taken from settings. Without retries, failed tasks are marked `abandoned`, their
  dependents are never dispatched, and a final `run_finished` trace event reports them as
  blocked. See [ADR 0002](docs/adr/0002-worker-execution.md).
- **Settings** (`orchestrator.config`): `ORCH_*` environment variables, validated. See
  [`.env.example`](.env.example).

## Planned

- Judge agent: accept / revise / retry per result
- Recovery: bounded retries (`ORCH_MAX_TASK_RETRIES`), reassignment through the planner,
  abandonment and blocked-task reporting
- Final synthesizer: accepted outputs plus unresolved issues
- Deterministic demo mode with a worker that fails, times out or returns invalid output (the
  pieces exist in tests; there is no demo entry point yet)
- Tool execution for workers (today only the allowed tool names reach the model)
- Structured logs, execution trace export, graph visualization
- Real LLM vendor providers behind `StructuredModel`

## Setup

Requires Python 3.12+ (developed on 3.14). From the repository root on Windows:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

On macOS/Linux use `.venv/bin/python` instead of `.venv\Scripts\python`.

## Commands

```powershell
.venv\Scripts\python -m pytest          # tests
.venv\Scripts\python -m ruff check .    # lint
.venv\Scripts\python -m ruff format .   # format (use --check in CI)
.venv\Scripts\python -m mypy src        # strict type check
```

## Running a plan

Both models below are `ScriptedModel`s (deterministic replay, not an LLM). The worker model is
keyed by task id so parallel workers replay deterministically.

```python
import asyncio

from orchestrator.config import OrchestratorSettings
from orchestrator.graph import build_graph, run_config
from orchestrator.providers import Delayed, ScriptedModel
from orchestrator.workers import worker_script_key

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
        "research": [{"summary": "Found 3 sources", "data": {"sources": 3}}],
        "outline": [Delayed(60, {"summary": "too slow"})],  # exceeds the timeout
        "write": [{"summary": "Draft written"}],
    },
    key=worker_script_key,
)
settings = OrchestratorSettings(worker_timeout_seconds=1)
graph = build_graph(ScriptedModel([plan]), settings, worker_model=workers)
final = asyncio.run(graph.ainvoke({"objective": "Write a report"}, config=run_config(settings)))
print(final["task_status"])  # research succeeded, outline abandoned, write pending
print(final["task_failures"])  # outline attempt 1: timeout
print(final["trace"][-1])  # run_finished: blocked {"write": ["outline"]}
```

`worker_model` defaults to the planner's model, which is what a single real provider would use.

## Layout

```
src/orchestrator/
  config.py                 settings (ORCH_*)
  schema.py                 domain models
  state.py                  LangGraph state and reducers
  graph.py                  graph assembly and run config
  planning/dependencies.py  plan validation, layers, ready/blocked sets
  planning/planner.py       planner node
  workers/scheduler.py      scheduler node: abandon failed, dispatch ready, report blocked
  workers/worker.py         worker node: one attempt under a timeout, failures as data
  providers/base.py         StructuredModel protocol, Message, InvalidModelOutputError
  providers/scripted.py     ScriptedModel (deterministic replay, single or keyed scripts)
docs/adr/                   architecture decision records
tests/
```
