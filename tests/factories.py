from collections.abc import Sequence

from pydantic import BaseModel

from orchestrator.providers import Message
from orchestrator.schema import Plan, Task, Verdict


def make_task(task_id: str, *depends_on: str) -> Task:
    return Task(
        id=task_id,
        title=f"Task {task_id}",
        instructions=f"Do {task_id}.",
        depends_on=depends_on,
    )


def make_plan(tasks: Sequence[Task], objective: str = "Test objective") -> Plan:
    return Plan(objective=objective, tasks=tuple(tasks))


class AcceptingJudge:
    """Test double, not an LLM: accepts every result it is asked to review.

    For tests about scheduling and workers, where the judge's decision is not under test.
    """

    def __init__(self) -> None:
        self.reviews = 0

    @property
    def name(self) -> str:
        return "accepting-judge"

    async def generate[T: BaseModel](self, messages: Sequence[Message], schema: type[T]) -> T:
        self.reviews += 1
        return schema.model_validate({"decision": Verdict.ACCEPT})
