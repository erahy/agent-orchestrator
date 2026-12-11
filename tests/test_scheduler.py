"""Scheduling decisions in isolation: what is dispatched, abandoned, blocked and sent."""

import pytest

from orchestrator.schema import (
    FailureKind,
    JudgeVerdict,
    Plan,
    ReviewFailure,
    Task,
    TaskFailure,
    TaskStatus,
    Verdict,
    WorkerResult,
)
from orchestrator.state import OrchestratorState
from orchestrator.workers import (
    SchedulerNode,
    SchedulerUpdate,
    dispatch_payloads,
    next_attempt,
    retry_cause,
    revision_feedback,
    schedule,
    upstream_context,
)
from tests.factories import make_plan, make_task

S = TaskStatus


def diamond() -> Plan:
    return make_plan(
        [make_task("a"), make_task("b", "a"), make_task("c", "a"), make_task("d", "b", "c")]
    )


def result(task_id: str, attempt: int = 1) -> WorkerResult:
    return WorkerResult(task_id=task_id, attempt=attempt, summary=f"{task_id} done")


def failure(task_id: str, attempt: int = 1) -> TaskFailure:
    return TaskFailure(
        task_id=task_id,
        attempt=attempt,
        kind=FailureKind.TIMEOUT,
        error_type="TimeoutError",
        message="slow",
    )


def schedule_once(state: OrchestratorState) -> SchedulerUpdate:
    """A pass with no retries allowed: the first failed attempt is final."""
    return schedule(state, max_attempts=1)


def state(
    plan: Plan | None,
    *,
    task_status: dict[str, TaskStatus] | None = None,
    results: dict[str, WorkerResult] | None = None,
    task_failures: list[TaskFailure] | None = None,
) -> OrchestratorState:
    return OrchestratorState(
        objective="test",
        plan=plan,
        task_status=task_status or {},
        results=results or {},
        task_failures=task_failures or [],
    )


def test_no_plan_schedules_nothing() -> None:
    assert schedule_once(state(None)) == {"task_status": {}, "reassignments": [], "trace": []}
    assert dispatch_payloads(state(None)) == []


def test_first_pass_dispatches_roots() -> None:
    plan = diamond()
    update = schedule_once(state(plan, task_status=dict.fromkeys(["a", "b", "c", "d"], S.PENDING)))

    assert update["task_status"] == {"a": S.RUNNING}
    [event] = update["trace"]
    assert (event.node, event.event, event.task_id) == ("scheduler", "task_dispatched", "a")
    assert event.detail == {"attempt": 1, "upstream": [], "unresolved_context_keys": []}


def test_dispatches_every_task_whose_dependencies_succeeded() -> None:
    statuses = {"a": S.SUCCEEDED, "b": S.PENDING, "c": S.PENDING, "d": S.PENDING}
    update = schedule_once(state(diamond(), task_status=statuses, results={"a": result("a")}))
    assert update["task_status"] == {"b": S.RUNNING, "c": S.RUNNING}


def test_failed_task_is_abandoned_and_its_dependents_reported_blocked() -> None:
    statuses = {"a": S.SUCCEEDED, "b": S.FAILED, "c": S.SUCCEEDED, "d": S.PENDING}
    update = schedule_once(
        state(
            diamond(),
            task_status=statuses,
            results={"a": result("a"), "c": result("c")},
            task_failures=[failure("b")],
        )
    )

    assert update["task_status"] == {"b": S.ABANDONED}
    abandoned, finished = update["trace"]
    assert (abandoned.event, abandoned.task_id) == ("task_abandoned", "b")
    assert finished.event == "run_finished"
    assert abandoned.detail["reason"] == "retry budget exhausted after 1 attempt(s)"
    assert abandoned.detail["kind"] == "timeout"
    assert finished.detail == {
        "succeeded": ["a", "c"],
        "unreviewed": [],
        "abandoned": ["b"],
        "blocked": {"d": ["b"]},
    }


def test_all_succeeded_finishes_with_nothing_blocked() -> None:
    statuses = dict.fromkeys(["a", "b", "c", "d"], S.SUCCEEDED)
    update = schedule_once(state(diamond(), task_status=statuses))
    assert update["task_status"] == {}
    [finished] = update["trace"]
    assert finished.detail["blocked"] == {}


def test_upstream_is_direct_dependencies_plus_context_keys_naming_ancestors() -> None:
    plan = make_plan(
        [
            make_task("a"),
            make_task("b", "a"),
            make_task("x"),
            Task(
                id="c",
                title="C",
                instructions="c",
                depends_on=("b",),
                context_keys=("a", "x", "notes"),
            ),
        ]
    )
    assert upstream_context(plan, "c") == (["a", "b"], ["x", "notes"])
    assert upstream_context(plan, "b") == (["a"], [])


def test_payloads_carry_only_the_running_tasks_upstream_results() -> None:
    statuses = {"a": S.SUCCEEDED, "b": S.SUCCEEDED, "c": S.SUCCEEDED, "d": S.RUNNING}
    results = {task_id: result(task_id) for task_id in "abc"}
    [payload] = dispatch_payloads(state(diamond(), task_status=statuses, results=results))

    assert payload["task"].id == "d"
    assert payload["attempt"] == 1
    assert payload["upstream"] == {"b": results["b"], "c": results["c"]}


def test_next_attempt_counts_past_results_and_failures_for_that_task_only() -> None:
    current = state(
        diamond(),
        results={"a": result("a", attempt=2)},
        task_failures=[failure("a", 1), failure("b", 1), failure("b", 2)],
    )
    assert next_attempt(current, "a") == 3
    assert next_attempt(current, "b") == 3
    assert next_attempt(current, "c") == 1


def verdict(task_id: str, decision: Verdict, attempt: int = 1, *reasons: str) -> JudgeVerdict:
    return JudgeVerdict(task_id=task_id, attempt=attempt, decision=decision, reasons=reasons)


def two_tasks() -> Plan:
    return make_plan([make_task("a"), make_task("b", "a")])


def test_failed_task_within_budget_is_retried_with_the_next_attempt() -> None:
    current = state(two_tasks(), task_status={"a": S.FAILED}, task_failures=[failure("a")])
    update = schedule(current, max_attempts=2)

    assert update["task_status"] == {"a": S.RUNNING}
    retry, dispatched = update["trace"]
    assert (retry.event, retry.task_id) == ("task_retry_scheduled", "a")
    assert retry.detail == {
        "next_attempt": 2,
        "cause": "failure",
        "failed_attempt": 1,
        "kind": "timeout",
        "error_type": "TimeoutError",
    }
    assert dispatched.detail["attempt"] == 2
    [payload] = dispatch_payloads({**current, "task_status": {"a": S.RUNNING}})
    assert (payload["attempt"], payload["feedback"]) == (2, ())


def test_failed_task_out_of_budget_is_abandoned() -> None:
    current = state(
        two_tasks(),
        task_status={"a": S.FAILED},
        task_failures=[failure("a", 1), failure("a", 2)],
    )
    update = schedule(current, max_attempts=2)

    assert update["task_status"] == {"a": S.ABANDONED}
    abandoned, finished = update["trace"]
    assert abandoned.detail["reason"] == "retry budget exhausted after 2 attempt(s)"
    assert abandoned.detail["failed_attempt"] == 2
    assert finished.detail["blocked"] == {"b": ["a"]}


def test_revise_verdict_reruns_the_task_with_the_judges_reasons() -> None:
    current = state(
        two_tasks(),
        task_status={"a": S.SUCCEEDED, "b": S.PENDING},
        results={"a": result("a")},
    )
    current["verdicts"] = {"a": verdict("a", Verdict.REVISE, 1, "cite a source")}
    update = schedule(current, max_attempts=3)

    assert update["task_status"] == {"a": S.RUNNING}, "b must wait for the revised result"
    retry = update["trace"][0]
    assert retry.detail["cause"] == "verdict"
    assert retry.detail["decision"] == "revise"
    assert retry.detail["reasons"] == ["cite a source"]
    [payload] = dispatch_payloads({**current, "task_status": {"a": S.RUNNING}})
    assert (payload["attempt"], payload["feedback"]) == (2, ("cite a source",))


def test_retry_verdict_reruns_the_task_without_feedback() -> None:
    current = state(two_tasks(), task_status={"a": S.SUCCEEDED}, results={"a": result("a")})
    current["verdicts"] = {"a": verdict("a", Verdict.RETRY, 1, "truncated")}
    schedule(current, max_attempts=2)
    [payload] = dispatch_payloads({**current, "task_status": {"a": S.RUNNING}})
    assert (payload["attempt"], payload["feedback"]) == (2, ())


def test_rejected_result_out_of_budget_is_abandoned_and_blocks_dependents() -> None:
    current = state(two_tasks(), task_status={"a": S.SUCCEEDED}, results={"a": result("a", 2)})
    current["verdicts"] = {"a": verdict("a", Verdict.REVISE, 2, "still wrong")}
    update = schedule(current, max_attempts=2)

    assert update["task_status"] == {"a": S.ABANDONED}
    assert update["trace"][-1].detail["blocked"] == {"b": ["a"]}


def test_accepted_and_stale_verdicts_do_not_cause_retries() -> None:
    accepted = state(two_tasks(), task_status={"a": S.SUCCEEDED}, results={"a": result("a")})
    accepted["verdicts"] = {"a": verdict("a", Verdict.ACCEPT)}
    assert retry_cause(accepted, "a") is None

    # A rejection of attempt 1 says nothing about attempt 2, which has not been reviewed yet.
    stale = state(two_tasks(), task_status={"a": S.SUCCEEDED}, results={"a": result("a", 2)})
    stale["verdicts"] = {"a": verdict("a", Verdict.REVISE, 1, "too short")}
    assert retry_cause(stale, "a") is None
    assert revision_feedback(stale, "a") == ()


def test_unreviewed_results_are_reported_when_the_run_finishes() -> None:
    current = state(
        two_tasks(),
        task_status={"a": S.SUCCEEDED, "b": S.SUCCEEDED},
        results={"a": result("a"), "b": result("b")},
    )
    current["review_failures"] = [
        ReviewFailure(
            task_id="b", attempt=1, kind=FailureKind.TIMEOUT, error_type="TimeoutError", message=""
        )
    ]
    [finished] = schedule(current, max_attempts=1)["trace"]
    assert finished.detail["succeeded"] == ["a", "b"]
    assert finished.detail["unreviewed"] == ["b"]


def test_max_attempts_must_be_positive() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        schedule(state(None), max_attempts=0)
    with pytest.raises(ValueError, match="must not be negative"):
        SchedulerNode(max_task_retries=-1)
    assert SchedulerNode(max_task_retries=2).max_attempts == 3
