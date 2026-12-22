# ADR 0004: Final synthesizer and the unresolved-issue contract

- Status: accepted
- Date: 2026-12-08

## Context

Milestone 8 left the run ending at `END` with a `run_finished` trace event. The objective needs a
final result that combines accepted outputs and explains what is unresolved. A model writes the
combined answer, but a model can also leave out inconvenient facts, such as a task that was
abandoned, so the report cannot depend on it mentioning them.

## Decisions

### 1. One synthesizer node between the scheduler and END

The scheduler's router sends the run to `synthesizer` instead of `END` when nothing is ready.
The node runs exactly once per run, including when planning failed (there is no plan, so the
scheduler dispatches nothing). It writes `final_report` (last value wins) and one
`run_synthesized` trace event.

### 2. Only accepted results are synthesized

A result reaches the model only if its task is `succeeded` and the judge's verdict on that same
attempt is `accept`. Unreviewed results (ADR 0003: kept after a failed review) stay in `results`
but are not used in the answer; they are listed as unresolved instead. Using an unchecked result
in the final answer would undo the reason the judge exists.

### 3. The orchestrator owns the issue list; the model only adds to it

The model returns a `SynthesisOutput`: summary, contributions (which accepted task supplied
what), and its own limitations. The orchestrator builds the `FinalReport` and puts its own
issues first: planning failure, abandoned tasks with the cause of their last attempt (the later
of the last failure and the last rejection), blocked tasks with their blockers, unreviewed
results. Model limitations are appended as `model_noted`. The model is told what is unresolved
so it can word the summary honestly, but it cannot remove an entry.

### 4. Outcome is computed, not reported by the model

`failed` when there is no plan or no accepted result (the model is not called); `complete` when
every task was accepted, the synthesis succeeded and no issue was raised; `partial` otherwise.

### 5. A failed synthesis is an issue, not an exception

Exceptions, a timeout under `ORCH_SYNTHESIZER_TIMEOUT_SECONDS`, output that does not validate,
and contributions that name a task that was not accepted all produce a report with no summary,
outcome `partial`, and a `synthesis_failed` issue. There is no re-ask: the accepted results are
still in state and nothing downstream depends on the summary. A re-ask can be added later in the
same bounded style as the planner's if real providers need it.

## Consequences

- Every run ends with a `final_report`, which the demo entry point can print directly.
- A `not_finished` issue kind exists for a task that is neither terminal nor blocked at the end.
  The scheduler's invariants make this unreachable today; it is reported rather than hidden if
  they are ever broken.
- The synthesizer does not resolve conflicts between results itself; it can only report them as
  limitations.

## Addendum (2026-12-22): a failed synthesis is asked again

Decision 5 ended the run on the first failure. The synthesizer is the last model call of a run, so one
dropped connection or malformed reply cost the user the combined answer after all the work was done.

- The synthesizer now makes up to `ORCH_SYNTHESIZER_MAX_ATTEMPTS` calls (default 2, 1 restores the old
  behaviour), each with its own `ORCH_SYNTHESIZER_TIMEOUT_SECONDS`. All attempts happen inside the
  one node execution, so they cost no graph steps.
- Output that does not validate, or that names a task that was not accepted, is sent back with the
  reasons, as the planner does. After an exception or a timeout there is nothing to correct and the
  same request is repeated.
- Every failed attempt is a `synthesis_failed` trace event (attempt, kind, error type, message), also
  when a later attempt succeeds. A recovered failure is not an unresolved issue: the answer is whole.
  After the last attempt the fallback of decision 5 applies unchanged.
- The failure demo does not include a synthesis failure. Its story is about worker failures, and a
  failure at the end would add a second one; the timeline lines are covered by tests instead.
