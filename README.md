# agent-orchestrator

Multi-agent orchestration on [LangGraph](https://github.com/langchain-ai/langgraph): a planner
breaks an objective into dependent tasks, workers run them in parallel, a judge checks each
result, failed work is retried within fixed bounds, and a synthesizer reports accepted outputs
alongside unresolved issues.

**Status: early.** The planner, parallel workers, judge, bounded retries and the final
synthesizer run end to end with deterministic scripted models. There is no planner reassignment,
no demo entry point and no real LLM provider yet. Everything marked *planned* below is not
implemented.

## What exists today

- **Domain schema** (`orchestrator.schema`): `Task`, `Plan`, `TaskStatus`, `WorkerOutput`,
  `WorkerResult`, `TaskFailure`, `PlannerFailure`, `JudgeOutput`, `JudgeVerdict`,
  `ReviewFailure`, `TraceEvent`, and the synthesis models `SynthesisOutput`, `FinalReport`,
  `UnresolvedIssue`. Pydantic v2, frozen, unknown fields rejected.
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
  each judge pass. It marks every ready task `running` and the graph fans them out with
  `Send`, one worker per task. A worker gets only its task (including the tool names it may
  use), its attempt number, the results of its direct dependencies plus any ancestor named in
  its `context_keys`, and, on a revision, the judge's reasons. Each attempt runs under
  `ORCH_WORKER_TIMEOUT_SECONDS`; a provider exception, a timeout or output that fails
  validation becomes a `TaskFailure` (kind, error type, message, attempt) and the task is
  marked `failed`, never crashing the run. Tool names are passed to the model in the prompt; no
  tool is executed yet.
- **Judge** (`orchestrator.judge`): runs once after every worker superstep and reviews each new
  result concurrently, each review under `ORCH_JUDGE_TIMEOUT_SECONDS`. The model returns a
  `JudgeOutput` (`accept`, `revise` with reasons, or `retry` with reasons); the orchestrator
  stamps the task id and attempt onto it as a `JudgeVerdict`. If the review itself fails, the
  result is kept, recorded as a `ReviewFailure` and reported as unreviewed; it does not cost
  the worker a retry.
- **Retry policy** (in the scheduler): a failed attempt and a rejected result are handled the
  same way. The task becomes `retrying` while it has used fewer than
  `ORCH_MAX_TASK_RETRIES + 1` attempts, otherwise `abandoned`; dependents never start on a
  rejected result. Every decision is a trace event with its cause (`task_retry_scheduled`,
  `task_abandoned`). See [ADR 0003](docs/adr/0003-judge-and-retries.md).
- **Synthesizer** (`orchestrator.synthesis`): runs once when nothing is left to dispatch. Only
  results the judge accepted are given to the model, which returns a `SynthesisOutput`
  (summary, what each result contributed, its own limitations). The orchestrator wraps it in a
  `FinalReport` with an outcome (`complete`, `partial`, `failed`) and always appends the
  unresolved issues it can determine itself: planning failure, abandoned tasks with their last
  failure or rejection, blocked tasks, unreviewed results. A failed synthesis call (exception,
  timeout under `ORCH_SYNTHESIZER_TIMEOUT_SECONDS`, invalid output, or a contribution naming a
  task that was not accepted) is one more unresolved issue, not a crash. See
  [ADR 0004](docs/adr/0004-synthesizer.md).
- **Graph** (`orchestrator.graph`):
  `START -> planner -> scheduler -(Send)-> worker -> judge -> scheduler ... -> synthesizer -> END`,
  run with a recursion limit taken from settings. Dependents of an abandoned task are never
  dispatched; the `run_finished` trace event and the final report list them as blocked.
  See [ADR 0002](docs/adr/0002-worker-execution.md).
- **Settings** (`orchestrator.config`): `ORCH_*` environment variables, validated. See
  [`.env.example`](.env.example).

## Planned

- Recovery: reassignment of abandoned tasks through the planner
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
settings = OrchestratorSettings(worker_timeout_seconds=1, max_task_retries=1)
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

## Layout

```
src/orchestrator/
  config.py                 settings (ORCH_*)
  schema.py                 domain models
  state.py                  LangGraph state and reducers
  graph.py                  graph assembly and run config
  planning/dependencies.py  plan validation, layers, ready/blocked sets
  planning/planner.py       planner node
  workers/scheduler.py      scheduler node: retry policy, dispatch ready, report blocked
  workers/worker.py         worker node: one attempt under a timeout, failures as data
  judge/judge.py            judge node: concurrent reviews, verdicts and review failures
  synthesis/synthesizer.py  synthesizer node: final report from accepted results + issues
  providers/base.py         StructuredModel protocol, Message, InvalidModelOutputError
  providers/scripted.py     ScriptedModel (deterministic replay, single or keyed scripts)
docs/adr/                   architecture decision records
tests/
```
