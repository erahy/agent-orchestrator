"""Pure functions over a plan's dependency graph: validation, layering and scheduling queries.

Edges point from a task to the tasks it depends on. Every query that needs an acyclic graph
validates the plan first and raises :class:`PlanValidationError` otherwise.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from orchestrator.schema import Plan, Task, TaskStatus

_DISPATCHABLE = frozenset({TaskStatus.PENDING, TaskStatus.RETRYING})


class IssueCode(StrEnum):
    DUPLICATE_ID = "duplicate_id"
    UNKNOWN_DEPENDENCY = "unknown_dependency"
    SELF_DEPENDENCY = "self_dependency"
    CYCLE = "cycle"
    UNKNOWN_TOOL = "unknown_tool"


@dataclass(frozen=True, slots=True)
class PlanIssue:
    code: IssueCode
    message: str
    task_ids: tuple[str, ...]
    """Tasks involved. For a cycle, the path in dependency order, ending where it started."""


class PlanValidationError(ValueError):
    def __init__(self, issues: Sequence[PlanIssue]) -> None:
        self.issues = tuple(issues)
        summary = "; ".join(issue.message for issue in self.issues)
        super().__init__(f"invalid plan ({len(self.issues)} issue(s)): {summary}")


def find_plan_issues(tasks: Sequence[Task]) -> list[PlanIssue]:
    """Return every structural problem in ``tasks``, in a deterministic order.

    Self-dependencies and unknown dependencies are reported on their own and left out of cycle
    detection. When an id is duplicated, cycle detection uses the union of its dependencies.
    """
    issues: list[PlanIssue] = []

    seen: set[str] = set()
    duplicates: list[str] = []
    for task in tasks:
        if task.id in seen and task.id not in duplicates:
            duplicates.append(task.id)
        seen.add(task.id)
    issues.extend(
        PlanIssue(IssueCode.DUPLICATE_ID, f"task id '{task_id}' is used more than once", (task_id,))
        for task_id in duplicates
    )

    graph: dict[str, list[str]] = {task.id: [] for task in tasks}
    for task in tasks:
        for dep in task.depends_on:
            if dep == task.id:
                issues.append(
                    PlanIssue(
                        IssueCode.SELF_DEPENDENCY,
                        f"task '{task.id}' depends on itself",
                        (task.id,),
                    )
                )
            elif dep not in graph:
                issues.append(
                    PlanIssue(
                        IssueCode.UNKNOWN_DEPENDENCY,
                        f"task '{task.id}' depends on unknown task '{dep}'",
                        (task.id, dep),
                    )
                )
            elif dep not in graph[task.id]:
                graph[task.id].append(dep)

    issues.extend(
        PlanIssue(IssueCode.CYCLE, f"dependency cycle: {' -> '.join(path)}", path)
        for path in _find_cycles(graph)
    )
    return issues


def validate_plan(plan: Plan) -> None:
    issues = find_plan_issues(plan.tasks)
    if issues:
        raise PlanValidationError(issues)


def topological_layers(plan: Plan) -> list[list[str]]:
    """Group task ids into layers; every task's dependencies sit in earlier layers.

    Tasks in one layer are independent of each other and can run in parallel. Within a layer,
    ids keep their plan order.
    """
    validate_plan(plan)
    placed: set[str] = set()
    remaining = list(plan.tasks)
    layers: list[list[str]] = []
    while remaining:
        layer = [task.id for task in remaining if placed.issuperset(task.depends_on)]
        layers.append(layer)
        placed.update(layer)
        remaining = [task for task in remaining if task.id not in placed]
    return layers


def ready_tasks(plan: Plan, statuses: Mapping[str, TaskStatus]) -> list[str]:
    """Ids of tasks that can be dispatched now, in plan order.

    A task is ready when its status is ``pending`` or ``retrying`` and every dependency has
    ``succeeded``. Tasks missing from ``statuses`` count as ``pending``.
    """
    validate_plan(plan)
    _check_known_ids(plan, statuses)
    return [
        task.id
        for task in plan.tasks
        if statuses.get(task.id, TaskStatus.PENDING) in _DISPATCHABLE
        and all(statuses.get(dep) is TaskStatus.SUCCEEDED for dep in task.depends_on)
    ]


def ancestors(plan: Plan, task_id: str) -> list[str]:
    """Ids of every direct or transitive dependency of ``task_id``, in plan order.

    Once a task is ready, all of these have succeeded, so their results are safe to read.
    """
    validate_plan(plan)
    by_id = {task.id: task for task in plan.tasks}
    if task_id not in by_id:
        raise ValueError(f"task '{task_id}' is not in the plan")
    found: set[str] = set()
    stack = list(by_id[task_id].depends_on)
    while stack:
        dep = stack.pop()
        if dep not in found:
            found.add(dep)
            stack.extend(by_id[dep].depends_on)
    return [task.id for task in plan.tasks if task.id in found]


def blocked_tasks(plan: Plan, statuses: Mapping[str, TaskStatus]) -> dict[str, tuple[str, ...]]:
    """Map each non-terminal task that can never run to the abandoned tasks that block it.

    A task is blocked when any direct or transitive dependency is ``abandoned``. The blocking
    ids are listed in plan order. Abandoned tasks themselves are not reported as blocked.
    """
    layers = topological_layers(plan)
    _check_known_ids(plan, statuses)
    by_id = {task.id: task for task in plan.tasks}
    order = {task.id: index for index, task in enumerate(plan.tasks)}
    abandoned_upstream: dict[str, frozenset[str]] = {}
    for layer in layers:
        for task_id in layer:
            upstream: set[str] = set()
            for dep in by_id[task_id].depends_on:
                upstream |= abandoned_upstream[dep]
                if statuses.get(dep) is TaskStatus.ABANDONED:
                    upstream.add(dep)
            abandoned_upstream[task_id] = frozenset(upstream)

    return {
        task.id: tuple(sorted(abandoned_upstream[task.id], key=order.__getitem__))
        for task in plan.tasks
        if abandoned_upstream[task.id] and not statuses.get(task.id, TaskStatus.PENDING).is_terminal
    }


def _check_known_ids(plan: Plan, statuses: Mapping[str, TaskStatus]) -> None:
    known = {task.id for task in plan.tasks}
    unknown = sorted(set(statuses) - known)
    if unknown:
        raise ValueError(f"statuses reference tasks not in the plan: {', '.join(unknown)}")


def _find_cycles(graph: Mapping[str, Sequence[str]]) -> list[tuple[str, ...]]:
    """Iterative depth-first search; one cycle path per back edge found."""
    unvisited, in_progress, done = 0, 1, 2
    state = dict.fromkeys(graph, unvisited)
    cycles: list[tuple[str, ...]] = []

    for root in graph:
        if state[root] != unvisited:
            continue
        state[root] = in_progress
        path = [root]
        stack = [iter(graph[root])]
        while stack:
            for dep in stack[-1]:
                if state[dep] == unvisited:
                    state[dep] = in_progress
                    path.append(dep)
                    stack.append(iter(graph[dep]))
                    break
                if state[dep] == in_progress:
                    cycles.append((*path[path.index(dep) :], dep))
            else:
                state[path.pop()] = done
                stack.pop()
    return cycles
