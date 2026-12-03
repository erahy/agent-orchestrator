# agent-orchestrator

Multi-agent orchestration on [LangGraph](https://github.com/langchain-ai/langgraph): a planner
breaks an objective into dependent tasks, workers run them in parallel, a judge checks each
result, failed work is retried within fixed bounds, and a synthesizer reports accepted outputs
alongside unresolved issues.

**Status: day 1.** Only the planner and the foundations under it exist. Everything marked
*planned* below is not implemented.

## What exists today

- **Domain schema** (`orchestrator.schema`): `Task`, `Plan`, `TaskStatus`, `WorkerResult`,
  `TaskFailure`, `PlannerFailure`, `JudgeVerdict`, `TraceEvent`. Pydantic v2, frozen, unknown
  fields rejected.
- **Graph state** (`orchestrator.state`): a `TypedDict` with reducers so parallel nodes can
  write results, statuses, failures and trace events in the same step without overwriting each
  other. See [ADR 0001](docs/adr/0001-architecture-and-state-design.md).
- **Dependency management** (`orchestrator.planning.dependencies`): validates a plan
  (duplicate ids, unknown dependencies, self-dependencies, cycles with the cycle path),
  computes topological layers, the ready set for given statuses, and tasks blocked by an
  abandoned dependency.
- **Provider abstraction** (`orchestrator.providers`): the `StructuredModel` protocol (messages
  plus a Pydantic schema in, validated instance out) and `ScriptedModel`, a deterministic
  provider for tests and demo mode. `ScriptedModel` is not an LLM; it replays pre-scripted
  responses, including malformed output and exceptions.
- **Planner node** (`orchestrator.planning.planner`): asks the model for a `Plan`, validates
  the schema and the dependency graph, records each rejected attempt as a `PlannerFailure`,
  and re-asks up to a configured limit. It never raises for bad output.
- **Graph** (`orchestrator.graph`): `START -> planner -> END`, run with a recursion limit taken
  from settings.
- **Settings** (`orchestrator.config`): `ORCH_*` environment variables, validated. See
  [`.env.example`](.env.example).

## Planned

- Parallel worker execution via `Send` fan-out, each worker getting only its task's tools and
  context, with hard timeouts (`ORCH_WORKER_TIMEOUT_SECONDS`)
- Judge agent: accept / revise / retry per result
- Recovery: bounded retries (`ORCH_MAX_TASK_RETRIES`), reassignment through the planner,
  abandonment and blocked-task reporting
- Final synthesizer: accepted outputs plus unresolved issues
- Deterministic demo mode with a worker that fails, times out or returns invalid output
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

## Using the planner

```python
import asyncio

from orchestrator.config import OrchestratorSettings
from orchestrator.graph import build_graph, run_config
from orchestrator.providers import ScriptedModel

plan = {
    "objective": "Write a report",
    "tasks": [
        {"id": "research", "title": "Research", "instructions": "Collect sources."},
        {"id": "write", "title": "Write", "instructions": "Draft it.", "depends_on": ["research"]},
    ],
}
settings = OrchestratorSettings()
model = ScriptedModel([plan])
graph = build_graph(model, settings)
final = asyncio.run(graph.ainvoke({"objective": "Write a report"}, config=run_config(settings)))
print(final["plan"], final["planner_failures"])
```

## Layout

```
src/orchestrator/
  config.py                 settings (ORCH_*)
  schema.py                 domain models
  state.py                  LangGraph state and reducers
  graph.py                  graph assembly and run config
  planning/dependencies.py  plan validation, layers, ready/blocked sets
  planning/planner.py       planner node
  providers/base.py         StructuredModel protocol, Message, InvalidModelOutputError
  providers/scripted.py     ScriptedModel (deterministic, tests and demo mode)
docs/adr/                   architecture decision records
tests/
```
