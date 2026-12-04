# ADR 0002: Worker execution, scheduling and deterministic scripted replay

- Status: accepted
- Date: 2026-12-04

## Context

Milestone 5 adds parallel workers. Tasks whose dependencies have succeeded must run concurrently
via LangGraph `Send`, each worker must see only its own task and the upstream results it needs,
every attempt needs a hard timeout, and a bad attempt must become data in state rather than an
exception that stops the run. The judge and retries come later, so this change has to terminate
without them. Tests and demo mode drive workers with `ScriptedModel`, which replayed responses in
call order and so was not deterministic once calls run concurrently.

## Decisions

### 1. A separate scheduler node, reached by plain edges

```
START -> planner -> scheduler --(Send per ready task)--> worker -> scheduler -> ... -> END
```

Routing lives on a `scheduler` node, not on a conditional edge out of `worker`. A conditional
edge on the worker runs once per worker execution and sees only that worker's own writes, so
with B and C running in parallel, neither branch would see both succeed and D would never be
dispatched (or, in other shapes, a task could be dispatched twice). A plain edge
`worker -> scheduler` makes LangGraph run the scheduler once, in the next superstep, after all
workers of the step have merged their updates.

The scheduler writes `running` for every task it dispatches, and the router after it sends one
worker per `running` task. Every worker ends in `succeeded` or `failed`, so after a worker step
nothing is left `running` and the running set is exactly what the last pass dispatched; no extra
"to dispatch" key is needed in state.

`Send` stays in `graph.py` (the router); the scheduler only builds plain `WorkerInput`
payloads, keeping LangGraph imports to `graph.py` and `state.py` as ADR 0001 requires.

### 2. Termination without retries

Only `pending` and `retrying` tasks are dispatched and nothing sets `retrying` yet, so each task
runs at most once. Each scheduler pass turns `failed` into `abandoned` (the placeholder for the
recovery policy, which will choose between `retrying` and `abandoned`). When nothing is ready the
router returns END and the scheduler records a `run_finished` trace event listing succeeded,
abandoned and blocked tasks (`blocked_tasks`). Blocked tasks stay `pending` in `task_status`.
`ORCH_MAX_TASK_RETRIES` is still unused. `recursion_limit` remains the backstop; each dependency
layer costs two supersteps (worker, scheduler), so the default of 50 allows 24 layers.

### 3. What a worker sees

`WorkerInput` is the task (including `required_tools`), the attempt number, and the results of
the task's direct dependencies plus any transitive dependency named in `context_keys`. All of
those have succeeded before the task is ready, so the payload never depends on timing. Context
keys that name anything else (a non-upstream task, or shared context, which does not exist yet)
are left out and listed as `unresolved_context_keys` in the `task_dispatched` trace event.

The model returns `WorkerOutput` (summary, data). The orchestrator adds `task_id` and `attempt`
to make the `WorkerResult`, so a model cannot misattribute output. The attempt number is one
more than the highest attempt already recorded for the task, so retries will not need a new key.

### 4. Timeouts and failure classification

Each attempt runs inside `asyncio.timeout(worker_timeout_seconds)`, which cancels the provider
call. `asyncio.timeout` is used rather than `asyncio.wait_for` because its `expired()` tells a
real budget overrun apart from a `TimeoutError` raised by the provider itself (e.g. an HTTP read
timeout), which is recorded as `exception`. `InvalidModelOutputError` and pydantic
`ValidationError` are `invalid_output`; any other `Exception` is `exception`. Cancellation
(`CancelledError`) is not caught.

### 5. Keyed scripts in ScriptedModel

`ScriptedModel.keyed(scripts, key=...)` holds one script and one cursor per key. `key` maps the
request (messages, schema name) to a script key and must depend only on the request. Workers use
`worker_script_key`, which reads the task id from the first line of the worker prompt
(`Task id: <id>`). The single-script constructor is unchanged for the planner.

Considered and rejected: adding a key argument to `StructuredModel.generate` (leaks a test
concern into the vendor-neutral protocol); a context variable set by the worker (hidden
coupling); one model instance per task (changes how the graph is built for every provider).

`Delayed(seconds, response)` scripts a slow response, so timeouts can be produced
deterministically.

## Consequences

- The judge can be inserted between worker and scheduler, and recovery replaces the
  failed-to-abandoned step, without changing the state schema.
- `build_graph` takes an optional `worker_model`; it defaults to the planner's model.
- Tool names reach the model only as prompt text. Tool execution is not implemented.
