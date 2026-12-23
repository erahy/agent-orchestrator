# ADR 0003: Judge node and the retry budget

- Status: accepted
- Date: 2026-12-07

## Context

Milestones 7-9 add a judge that reviews every worker result and a bounded retry mechanism.
Two kinds of bad attempt now exist: a worker attempt that failed outright (exception, timeout,
invalid output; ADR 0002) and a result that validated but that the judge rejected. Both have to
be retried within `ORCH_MAX_TASK_RETRIES`, dependents must never start on a rejected result, and
the run must still terminate.

## Decisions

### 1. The judge is a node after the worker step, not part of the worker

```
START -> planner -> scheduler --(Send)--> worker -> judge -> scheduler -> ... -> END
```

The judge runs once per superstep (plain edge, as for the scheduler in ADR 0002), so it sees all
the results that step produced and reviews them concurrently with `asyncio.gather`. Reviewing
inside the worker would hide the review from the trace as a separate step and would mix two
model roles, with two timeouts, in one node.

### 2. The judge records verdicts; the scheduler owns the retry decision

The judge writes `verdicts` (keyed by task id, latest attempt wins, same reducer rules as
`results`) and never changes a task's status. The scheduler, which runs next, computes one
`retry_cause` per task: the latest `TaskFailure` of a `failed` task, or a non-accept verdict on
the latest result of a `succeeded` task. Either way the same budget applies:

- fewer than `max_task_retries + 1` attempts used: `retrying`, then dispatched in the same pass;
- otherwise: `abandoned`, and dependents are reported as blocked.

Keeping one policy in one place means a timeout and a "revise" cannot drift into different
retry rules, and every decision is one trace event with its cause (`task_retry_scheduled` or
`task_abandoned`, with `cause: failure | verdict`).

A rejected task stays `succeeded` for the moment between the judge and the scheduler. That is
safe because nothing dispatches in between: the scheduler converts it to `retrying` before it
computes the ready set, so dependents never see the rejected result.

### 3. `revise` carries feedback, `retry` does not

`revise` means "fixable, here is what to fix": the next attempt's prompt lists the judge's
reasons. `retry` means "this attempt is broken in a way feedback will not fix" (truncated,
unrelated): the task is re-run unchanged. Reasons are required for both, so the trace always says
why.

### 4. The model never names the task or attempt it judges

As with `WorkerOutput` / `WorkerResult`, the model returns `JudgeOutput` (decision and reasons,
unknown fields rejected) and the orchestrator stamps `task_id` and `attempt` onto it. A verdict
can therefore never be attached to the wrong task or to an attempt that was not reviewed.

### 5. A failed review keeps the result and flags it (fail open, visibly)

If the judge call raises, times out (`ORCH_JUDGE_TIMEOUT_SECONDS`) or returns an invalid verdict,
the result is kept, a `ReviewFailure` is recorded and the task is listed under `unreviewed` in
`run_finished`. Alternatives considered:

- *Retry the worker*: spends the worker's retry budget on a judge problem and discards a result
  that may be fine.
- *Abandon the task*: one judge outage would block the whole downstream graph.
- *Re-ask the judge until it answers*: needs its own budget and can loop; possible later.

Failing open is acceptable because the output is never silently trusted: the unreviewed flag
travels to the end of the run, and the synthesizer (next milestone) will report it as an
unresolved issue.

## Consequences

- Each dependency layer now costs three graph steps (scheduler, worker, judge) and each retry
  three more, so `ORCH_MAX_GRAPH_STEPS=50` covers roughly 16 layer-or-retry rounds.
- Judge and worker scripts in tests are keyed by the same `Task id:` first line
  (`task_script_key`, renamed from `worker_script_key`).
- Planner reassignment of abandoned tasks is still open; today abandonment is final.

## Addendum (2026-12-23): a failed review is asked again

Decision 5 gave up on a review after its first failure, and left "re-ask the judge" open because it
needs a budget of its own. An unreviewed result is left out of the final answer, so one dropped
connection or malformed verdict could cost the user a good result. The planner and the synthesizer
already ask again.

- The judge now makes up to `ORCH_JUDGE_MAX_ATTEMPTS` calls per worker result (default 2, 1 restores
  the old behaviour), each with its own `ORCH_JUDGE_TIMEOUT_SECONDS`. They happen inside the one node
  execution, so they cost no graph steps, and nothing is taken from the worker's retry budget.
- An invalid verdict is sent back with the reasons. After an exception or a timeout the same request
  is repeated.
- Results are still reviewed concurrently: asking again for one does not delay the calls for the
  others. The judge step as a whole ends when its slowest review does, so its worst case is now the
  timeout times the number of attempts.
- Failing open (decision 5) is unchanged and applies after the last attempt. `ReviewFailure` is
  recorded only then, and its `attempt` still means the worker attempt.
- Every failed call is a trace event with a `review_attempt` number: `review_attempt_failed` when the
  judge was asked again, `review_failed` for the one that ended the review.
