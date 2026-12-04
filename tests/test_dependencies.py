import pytest

from orchestrator.planning.dependencies import (
    IssueCode,
    PlanValidationError,
    ancestors,
    blocked_tasks,
    find_plan_issues,
    ready_tasks,
    topological_layers,
    validate_plan,
)
from orchestrator.schema import Plan, TaskStatus
from tests.factories import make_plan, make_task

S = TaskStatus


def diamond() -> Plan:
    """a -> (b, c) -> d, plus an independent e."""
    return make_plan(
        [
            make_task("a"),
            make_task("b", "a"),
            make_task("c", "a"),
            make_task("d", "b", "c"),
            make_task("e"),
        ]
    )


class TestValidation:
    def test_valid_plan_has_no_issues(self) -> None:
        assert find_plan_issues(diamond().tasks) == []
        validate_plan(diamond())

    def test_duplicate_ids(self) -> None:
        issues = find_plan_issues([make_task("a"), make_task("b"), make_task("a"), make_task("a")])
        assert [(i.code, i.task_ids) for i in issues] == [(IssueCode.DUPLICATE_ID, ("a",))]

    def test_unknown_dependency(self) -> None:
        issues = find_plan_issues([make_task("a"), make_task("b", "a", "ghost")])
        assert [(i.code, i.task_ids) for i in issues] == [
            (IssueCode.UNKNOWN_DEPENDENCY, ("b", "ghost"))
        ]
        assert issues[0].message == "task 'b' depends on unknown task 'ghost'"

    def test_self_dependency_is_not_also_reported_as_cycle(self) -> None:
        issues = find_plan_issues([make_task("a", "a")])
        assert [(i.code, i.task_ids) for i in issues] == [(IssueCode.SELF_DEPENDENCY, ("a",))]

    def test_cycle_reports_path(self) -> None:
        issues = find_plan_issues(
            [make_task("a", "c"), make_task("b", "a"), make_task("c", "b"), make_task("d")]
        )
        assert [(i.code, i.task_ids) for i in issues] == [(IssueCode.CYCLE, ("a", "c", "b", "a"))]
        assert issues[0].message == "dependency cycle: a -> c -> b -> a"

    def test_two_node_cycle_reached_from_outside(self) -> None:
        issues = find_plan_issues([make_task("x", "y"), make_task("y", "z"), make_task("z", "y")])
        assert [i.task_ids for i in issues] == [("y", "z", "y")]

    def test_two_disjoint_cycles_are_both_reported(self) -> None:
        issues = find_plan_issues(
            [make_task("a", "b"), make_task("b", "a"), make_task("c", "d"), make_task("d", "c")]
        )
        assert [i.task_ids for i in issues] == [("a", "b", "a"), ("c", "d", "c")]

    def test_cycle_through_duplicated_id_uses_union_of_dependencies(self) -> None:
        issues = find_plan_issues([make_task("a"), make_task("b", "a"), make_task("a", "b")])
        assert [(i.code, i.task_ids) for i in issues] == [
            (IssueCode.DUPLICATE_ID, ("a",)),
            (IssueCode.CYCLE, ("a", "b", "a")),
        ]

    def test_validate_plan_raises_with_every_issue(self) -> None:
        plan = make_plan([make_task("a", "a"), make_task("b", "missing"), make_task("b")])
        with pytest.raises(PlanValidationError) as excinfo:
            validate_plan(plan)
        assert [i.code for i in excinfo.value.issues] == [
            IssueCode.DUPLICATE_ID,
            IssueCode.SELF_DEPENDENCY,
            IssueCode.UNKNOWN_DEPENDENCY,
        ]
        assert "3 issue(s)" in str(excinfo.value)


class TestLayers:
    def test_diamond(self) -> None:
        assert topological_layers(diamond()) == [["a", "e"], ["b", "c"], ["d"]]

    def test_chain(self) -> None:
        plan = make_plan([make_task("c", "b"), make_task("b", "a"), make_task("a")])
        assert topological_layers(plan) == [["a"], ["b"], ["c"]]

    def test_all_independent(self) -> None:
        plan = make_plan([make_task("x"), make_task("y"), make_task("z")])
        assert topological_layers(plan) == [["x", "y", "z"]]

    def test_invalid_plan_raises(self) -> None:
        with pytest.raises(PlanValidationError, match="cycle"):
            topological_layers(make_plan([make_task("a", "b"), make_task("b", "a")]))


class TestReady:
    def test_initially_only_roots(self) -> None:
        assert ready_tasks(diamond(), {}) == ["a", "e"]

    def test_waits_for_every_dependency(self) -> None:
        statuses = {"a": S.SUCCEEDED, "b": S.SUCCEEDED, "c": S.RUNNING, "e": S.SUCCEEDED}
        assert ready_tasks(diamond(), statuses) == []
        statuses["c"] = S.SUCCEEDED
        assert ready_tasks(diamond(), statuses) == ["d"]

    def test_retrying_tasks_are_ready(self) -> None:
        statuses = {"a": S.SUCCEEDED, "b": S.RETRYING, "c": S.FAILED, "e": S.RUNNING}
        assert ready_tasks(diamond(), statuses) == ["b"]

    def test_failed_or_abandoned_dependency_is_not_satisfied(self) -> None:
        plan = make_plan([make_task("a"), make_task("b", "a")])
        assert ready_tasks(plan, {"a": S.FAILED}) == []
        assert ready_tasks(plan, {"a": S.ABANDONED}) == []

    def test_unknown_status_keys_rejected(self) -> None:
        with pytest.raises(ValueError, match="not in the plan: zz"):
            ready_tasks(diamond(), {"zz": S.PENDING})


class TestAncestors:
    def test_direct_and_transitive_dependencies_in_plan_order(self) -> None:
        assert ancestors(diamond(), "d") == ["a", "b", "c"]
        assert ancestors(diamond(), "b") == ["a"]
        assert ancestors(diamond(), "a") == []

    def test_unknown_task_rejected(self) -> None:
        with pytest.raises(ValueError, match="'zz' is not in the plan"):
            ancestors(diamond(), "zz")


class TestBlocked:
    def test_nothing_blocked_without_abandoned_tasks(self) -> None:
        assert blocked_tasks(diamond(), {"a": S.FAILED}) == {}

    def test_abandoned_root_blocks_all_descendants(self) -> None:
        assert blocked_tasks(diamond(), {"a": S.ABANDONED}) == {
            "b": ("a",),
            "c": ("a",),
            "d": ("a",),
        }

    def test_reports_every_abandoned_ancestor_in_plan_order(self) -> None:
        statuses = {"a": S.SUCCEEDED, "c": S.ABANDONED, "b": S.ABANDONED}
        assert blocked_tasks(diamond(), statuses) == {"d": ("b", "c")}

    def test_terminal_tasks_are_not_reported(self) -> None:
        plan = make_plan([make_task("a"), make_task("b", "a"), make_task("c", "b")])
        statuses = {"a": S.ABANDONED, "b": S.ABANDONED, "c": S.PENDING}
        assert blocked_tasks(plan, statuses) == {"c": ("a", "b")}
