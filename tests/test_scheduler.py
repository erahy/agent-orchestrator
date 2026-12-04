"""Scheduling decisions in isolation: what is dispatched, abandoned, blocked and sent."""

from orchestrator.schema import FailureKind, Plan, Task, TaskFailure, TaskStatus, WorkerResult
from orchestrator.state import OrchestratorState
from orchestrator.workers import dispatch_payloads, next_attempt, schedule, upstream_context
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
    assert schedule(state(None)) == {"task_status": {}, "trace": []}
    assert dispatch_payloads(state(None)) == []


def test_first_pass_dispatches_roots() -> None:
    plan = diamond()
    update = schedule(state(plan, task_status=dict.fromkeys(["a", "b", "c", "d"], S.PENDING)))

    assert update["task_status"] == {"a": S.RUNNING}
    [event] = update["trace"]
    assert (event.node, event.event, event.task_id) == ("scheduler", "task_dispatched", "a")
    assert event.detail == {"attempt": 1, "upstream": [], "unresolved_context_keys": []}


def test_dispatches_every_task_whose_dependencies_succeeded() -> None:
    statuses = {"a": S.SUCCEEDED, "b": S.PENDING, "c": S.PENDING, "d": S.PENDING}
    update = schedule(state(diamond(), task_status=statuses, results={"a": result("a")}))
    assert update["task_status"] == {"b": S.RUNNING, "c": S.RUNNING}


def test_failed_task_is_abandoned_and_its_dependents_reported_blocked() -> None:
    statuses = {"a": S.SUCCEEDED, "b": S.FAILED, "c": S.SUCCEEDED, "d": S.PENDING}
    update = schedule(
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
    assert finished.detail == {
        "succeeded": ["a", "c"],
        "abandoned": ["b"],
        "blocked": {"d": ["b"]},
    }


def test_all_succeeded_finishes_with_nothing_blocked() -> None:
    statuses = dict.fromkeys(["a", "b", "c", "d"], S.SUCCEEDED)
    update = schedule(state(diamond(), task_status=statuses))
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
