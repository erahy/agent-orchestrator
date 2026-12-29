# ADR 0006: Planner reassignment of abandoned tasks

- Status: accepted
- Date: 2026-12-11

## Context

Until now abandonment was final (ADR 0003): once a task used `ORCH_MAX_TASK_RETRIES + 1`
attempts, it was `abandoned` and every task downstream of it was blocked. Retrying the same task
again rarely helps when its approach is the problem (a price feed that always times out). The
planner knows the objective and can propose a different way to cover the same slice of it. This
must stay bounded: a replacement can fail too, and a replacement of a replacement must not loop.

## Decisions

### 1. A dedicated `reassign` node; the scheduler still makes every decision

```
scheduler --(Send per ready task)--> worker -> judge -> scheduler
scheduler --(abandoned task awaits reassignment)--> reassign -> scheduler
scheduler --(nothing ready, nothing to reassign)--> synthesizer -> END
```

The scheduler stays the single place that decides, once per superstep (ADR 0002), and stays
synchronous and model-free. In one pass it applies the retry policy and then, for every abandoned
task without a reassignment record, checks the budget:

- budget spent: it records a failed `Reassignment` and a `reassignment_failed` trace event; the
  task stays abandoned and its dependants are blocked, exactly as before this change;
- budget left: it dispatches nothing in this pass. The router sees no running task and an
  abandoned task without a record, and goes to `reassign`.

The `reassign` node makes the model call and writes the outcome; its plain edge back to the
scheduler means the next pass sees the new plan and dispatches the replacement together with
everything else that is ready.

Considered and rejected: calling the planner inside the scheduler. It saves two graph steps per
reassignment, but it makes the scheduler async, gives it a model dependency and a failure mode of
its own, and hides the planner call inside a scheduling step. ADR 0003 kept the judge out of the
worker for the same reasons.

Dispatch is deferred rather than run alongside the reassignment because a worker step and the
`reassign` node in the same superstep would both lead back to the scheduler on different
schedules (worker -> judge -> scheduler versus reassign -> scheduler), so the scheduler would run
before the judge had reviewed the step's results. Deferring costs the other ready tasks one round
trip (`reassign`, `scheduler`).

The router needs to know whether reassignment is enabled: with `ORCH_MAX_REASSIGNMENTS=0` the
scheduler writes no records, so "abandoned and no record" alone would loop. `build_graph` passes
the flag to `route_ready_tasks`.

### 2. One planner call per abandoned task; an unusable reply is a failed reassignment

The planner's model gets the objective, the current plan with each task's status, the abandoned
task, its failure history (every `TaskFailure` with kind, error type and message, and every judge
rejection with its reasons, read from the trace because `verdicts` keeps only the latest), and
the tasks that will depend on the replacement. It must return one `Task`.

A reply is used only if it validates as a `Task`, its id is new to the plan, it depends on no
abandoned task, and the plan with the replacement inserted passes `find_plan_issues` (no unknown
dependency, no cycle, for example a replacement that depends on one of the abandoned task's own
dependants). Anything else (invalid output, a provider exception, a rejected replacement) is
recorded as a failed reassignment with the reason, and the run continues as it would have without
reassignment.

There is no re-ask. The plan-level re-ask exists because without a plan nothing runs at all; here
the run already has a working fallback (report the task as abandoned). A re-ask would need its own
budget on top of the lineage budget, would make the step and time cost of one abandonment
depend on how often the model is wrong, and the planner has no timeout of its own (a known
limitation), so every extra call extends the worst case. It can be added later reusing
`ORCH_PLANNER_MAX_ATTEMPTS` if real models need it.

Waiting tasks are handled one after another, in plan order, so each reply is validated against
the plan the previous one produced, and a call-order `ScriptedModel` replays deterministically.

### 3. The plan is extended, not rewritten

The replacement is inserted right after the abandoned task. Every task that listed the abandoned
id in `depends_on` or `context_keys` now names the replacement instead, so it is no longer
blocked and its worker receives the replacement's result. The abandoned task stays in the plan
with status `abandoned`, its failures and results stay in state, and `task_reassigned` records
the abandoned id, the replacement id, the reason (the abandoned task's last failure or
rejection), the lineage origin and the re-pointed tasks.

### 4. The budget is per lineage, so loops are impossible

Each `Reassignment` record carries `origin_id`, the originally planned task the line of
replacements started from (a replacement inherits its predecessor's origin).
`ORCH_MAX_REASSIGNMENTS` (default 1, 0 to 5, 0 disables) caps accepted replacements per origin,
and every abandoned task gets at most one record. With budget 1, a replacement that is abandoned
too is not replaced again: the scheduler records `reassignment_failed` ("budget spent").

Total work stays bounded: a plan of `n` tasks can grow to at most `n * (1 + max_reassignments)`
tasks, each with at most `max_task_retries + 1` attempts. Each reassignment costs two extra
graph steps (`reassign`, `scheduler`) plus the replacement's own worker rounds; `recursion_limit`
(`ORCH_MAX_GRAPH_STEPS`) remains the backstop.

### 5. The report counts the replacement, not the original

`FinalReport.reassignments` lists every record, accepted or failed. An abandoned task with an
accepted replacement is not an unresolved issue by itself: the replacement now stands for that
slice of the objective and is reported like any other task (accepted, or abandoned / blocked /
unreviewed). When reassignment fails, the abandoned task and its blocked dependants are reported
exactly as before. `outcome` can therefore be `complete` when every remaining task, replacements
included, was accepted.

## Consequences

- The demo now shows `prices` timing out three times, being replaced by `quotes`, and `compare`
  (re-pointed to `quotes`) running; the run ends `complete`.
- Settings have a new `ORCH_MAX_REASSIGNMENTS`; existing graph tests that test final abandonment
  set it to 0.
- `abandon_reason` moved from the synthesizer to `orchestrator.planning.reassignment`, which the
  scheduler, the `reassign` node and the synthesizer share.
- Blocked tasks are still `pending` in `task_status`; a re-pointed dependant simply becomes ready
  once the replacement succeeds.
- The planner call in `reassign` has no timeout of its own, like the initial planning call.
  (Changed on 2026-12-19: both calls are bounded by `ORCH_PLANNER_TIMEOUT_SECONDS`, and a late
  replacement is a failed reassignment.)

## Addendum (2026-12-28): an unusable replacement is asked again

The planner had one call to write a replacement. A dropped connection or a reused task id was enough to
leave the task abandoned and everything behind it blocked, although every other model call in the graph
already had a second try.

- The `reassign` node now makes up to `ORCH_PLANNER_MAX_ATTEMPTS` calls per abandoned task (default 2, 1
  restores the old behaviour), each under its own `ORCH_PLANNER_TIMEOUT_SECONDS`. It is the same model in
  the same role as the initial plan, so there is no new setting.
- A reply that is not a valid `Task`, or that does not fit the plan (used id, abandoned or unknown
  dependency, cycle), goes back with the reasons. After an exception or a timeout the same request is
  repeated.
- `ORCH_MAX_REASSIGNMENTS` still counts accepted replacements, not calls. The calls happen inside one node
  execution and cost no graph steps, so the bounds of decision 4 are unchanged.
- Every failed call is a trace event with a `planner_attempt` number: `reassignment_attempt_failed` when the
  planner was asked again, `reassignment_failed` for the one that ended it. `Reassignment.failure` holds the
  last reason. A `reassignment_failed` without the number comes from the scheduler: the budget was spent
  and nobody was asked.

## Addendum (2026-12-29): the bound is part of the demo

The demo showed only the run in which the replacement works. `python -m orchestrator.demo --scenario
unrecovered` shows decision 4 taking effect: the replacement fails too, the lineage's budget is spent, the
dependant stays blocked and the report is `partial`. It is a scenario of its own rather than more tasks in
the first one, because one run has one outcome.
