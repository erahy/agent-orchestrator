# ADR 0001: Architecture and graph state design

- Status: accepted
- Date: 2026-12-03

## Context

The orchestrator will run a planner, then parallel workers, then a judge per task result, then
recovery with bounded retries, then a final synthesizer. Workers run concurrently inside one
LangGraph superstep (fan-out with `Send`). Failure handling has to be first-class: every failed
attempt must leave a structured record, and no loop may run unbounded. LLM vendors must be
swappable.

Today only the planner exists. This ADR fixes the decisions the later parts build on.

## Decisions

### 1. Module boundaries

| Module | Responsibility | Depends on |
|---|---|---|
| `orchestrator.schema` | Domain models (Task, Plan, TaskStatus, WorkerResult, TaskFailure, PlannerFailure, JudgeVerdict, TraceEvent) | pydantic |
| `orchestrator.state` | LangGraph state TypedDict and its reducers | schema |
| `orchestrator.planning.dependencies` | Pure graph functions: validation, layers, ready set, blocked set | schema |
| `orchestrator.planning.planner` | Planner node: objective to validated Plan | schema, providers, dependencies |
| `orchestrator.providers` | `StructuredModel` protocol and the deterministic `ScriptedModel` | pydantic |
| `orchestrator.graph` | Wires nodes into a `StateGraph`; per-run config | everything above, langgraph |
| `orchestrator.config` | `ORCH_*` settings | pydantic-settings |

Only `graph.py` and `state.py` know about LangGraph. The schema and dependency logic are plain
Python and are tested without a graph.

### 2. Provider abstraction

Agents depend on a single protocol:

```python
class StructuredModel(Protocol):
    @property
    def name(self) -> str: ...
    async def generate[T: BaseModel](self, messages: Sequence[Message], schema: type[T]) -> T: ...
```

A provider returns a validated instance or raises `InvalidModelOutputError` (schema name, raw
output, readable error list). Any other exception means the call itself failed. Nodes
never see vendor exception types or `pydantic.ValidationError` from model output.

The protocol is async because workers will need hard timeouts and real vendor SDKs have async
clients; `asyncio` cancellation is the reliable way to stop a slow call.

`ScriptedModel` is the only provider today. It is deterministic and is **not** an LLM: it
ignores message content and replays a fixed list of responses (JSON strings, dicts or
exceptions) through the same validation path. It drives the tests and will drive demo mode.

### 3. Domain models

- Frozen and `extra="forbid"`. A model response that adds or renames fields is invalid output,
  not silently accepted. The resulting JSON schema has `additionalProperties: false`, which
  vendor strict structured-output modes need.
- Task ids are restricted to `[A-Za-z0-9][A-Za-z0-9_.-]{0,63}` so they are safe as dict keys,
  log fields and node-path labels.
- Schema validation (field types, formats) is separate from graph validation (duplicate ids,
  unknown dependencies, self-dependencies, cycles). A schema-valid but structurally broken
  plan can then be represented and its problems reported precisely, including the cycle path.
- Planner failures use their own `PlannerFailure` model rather than a `TaskFailure` with a
  fake task id. Its `kind` separates `invalid_output` (did not match the schema),
  `invalid_plan` (dependency graph broken) and `exception` (provider error).

### 4. Task lifecycle

```
pending -> running -> succeeded
                   -> failed -> retrying -> running -> ...
                             -> abandoned
```

`succeeded` and `abandoned` are terminal. A task is ready when it is `pending` or `retrying`
and every dependency has `succeeded`. A non-terminal task is blocked when any direct or
transitive dependency is `abandoned`; it can never run and will be reported as unresolved.

### 5. Graph state and reducers

LangGraph applies each node's partial update through the reducer of every key it writes. When
several workers finish in the same superstep, their updates are folded into the state one
after another through the same reducers. A key without a reducer (a `LastValue` channel)
raises `InvalidUpdateError` if it is written twice in one step, so every key that parallel
nodes write needs a reducer that merges.

| Key | Type | Reducer | Why |
|---|---|---|---|
| `objective` | `str` | none (last value) | Set once from the run input. |
| `plan` | `Plan \| None` | none (last value) | Only the planner writes it. Replanning will replace it wholesale. |
| `task_status` | `dict[str, TaskStatus]` | `merge_statuses`: dict overlay, right wins | Each worker writes only its own task id, so concurrent writes touch different keys. A later step overwrites an earlier status, which is the intended transition. |
| `results` | `dict[str, WorkerResult]` | `merge_results`: keyed merge, highest `attempt` wins | Keying by task id makes concurrent writes for different tasks commute. Choosing by attempt number rather than arrival order means a late, stale attempt can never replace a newer one. Two *different* results for the same task and attempt raise `ConflictingResultError`: that can only come from dispatching the same attempt twice, which is a bug to surface rather than resolve arbitrarily. Identical re-delivery is accepted. A key that does not match the result's `task_id` raises `ValueError`. |
| `task_failures` | `list[TaskFailure]` | `operator.add` (append) | Failures are history, not state: every attempt's failure is kept so recovery and the synthesizer can see the full record. Appending commutes up to order. |
| `planner_failures` | `list[PlannerFailure]` | `operator.add` | Same reasoning. |
| `trace` | `list[TraceEvent]` | `operator.add` | Execution trace is an append-only event log. Events carry their own timestamps; list order between parallel workers is not meaningful. |

Reducers return new containers and never mutate their inputs.

Considered and rejected:

- **One shared `dict` per task with last-writer-wins:** a stale retry finishing late would
  overwrite a newer result.
- **Per-worker state keys (`result_task_a`, ...):** needs a dynamic schema and breaks typing.
- **Deduplicating failures/trace in the reducer:** two identical failure records from different
  attempts are distinct events; the attempt number already makes them distinguishable.

Judge verdicts are not in the state yet. They will be stored as an append-only list (verdict
history per task and attempt), for the same reasons as failures.

### 6. Bounds

- `ORCH_MAX_GRAPH_STEPS` is passed as LangGraph's `recursion_limit` on every run
  (`graph.run_config`), a hard cap on supersteps whatever the routing logic does.
- `ORCH_PLANNER_MAX_ATTEMPTS` caps planner calls per run, including re-asks.
- `ORCH_MAX_TASK_RETRIES` and `ORCH_WORKER_TIMEOUT_SECONDS` are defined and validated now and
  will be enforced by the worker and recovery nodes.

### 7. Planner behaviour

The planner asks the model for a `Plan`, then runs dependency validation. On invalid output or
an invalid plan it records a `PlannerFailure`, appends the rejected output and the reasons to
the conversation, and asks again, up to the configured number of attempts. On a provider
exception it records the failure and repeats the same request. If every attempt fails, the
update carries `plan=None` and the full failure list; the node does not raise. The planner
never repairs a plan itself (e.g. by dropping a dependency), because a silently altered plan
is worse than an explicit failure.

## Consequences

- Workers can be added as a `Send` fan-out without changing the state schema.
- The judge and recovery logic can read failure history and attempt numbers directly from
  state.
- State values are Pydantic models. A checkpointer added later must serialize them (LangGraph's
  default serializer supports Pydantic models).
- Adding a vendor provider means implementing `StructuredModel` and adding its name to
  `config.ModelProviderName`; agents do not change.
