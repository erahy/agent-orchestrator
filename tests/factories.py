from collections.abc import Sequence

from orchestrator.schema import Plan, Task


def make_task(task_id: str, *depends_on: str) -> Task:
    return Task(
        id=task_id,
        title=f"Task {task_id}",
        instructions=f"Do {task_id}.",
        depends_on=depends_on,
    )


def make_plan(tasks: Sequence[Task], objective: str = "Test objective") -> Plan:
    return Plan(objective=objective, tasks=tuple(tasks))
