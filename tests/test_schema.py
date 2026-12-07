import pytest
from pydantic import ValidationError

from orchestrator.schema import (
    JudgeOutput,
    JudgeVerdict,
    Plan,
    Task,
    TaskStatus,
    Verdict,
    WorkerResult,
)
from tests.factories import make_task


def test_task_accepts_lists_from_json_and_stores_tuples() -> None:
    task = Task.model_validate_json(
        '{"id": "b", "title": "B", "instructions": "do b", "depends_on": ["a"],'
        ' "required_tools": ["search"], "context_keys": ["a.result"]}'
    )
    assert task.depends_on == ("a",)
    assert task.required_tools == ("search",)
    assert task.context_keys == ("a.result",)


@pytest.mark.parametrize("bad_id", ["", "-starts-with-dash", "has space", "x" * 65])
def test_task_id_format(bad_id: str) -> None:
    with pytest.raises(ValidationError, match="id"):
        make_task(bad_id)


def test_task_rejects_blank_text() -> None:
    with pytest.raises(ValidationError, match="title"):
        Task(id="a", title="   ", instructions="x")


def test_task_rejects_duplicate_dependency_entries() -> None:
    with pytest.raises(ValidationError, match="duplicate entries: b"):
        Task(id="a", title="A", instructions="x", depends_on=("b", "b"))


def test_models_forbid_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="priority"):
        Task.model_validate({"id": "a", "title": "A", "instructions": "x", "priority": 1})


def test_plan_needs_at_least_one_task() -> None:
    with pytest.raises(ValidationError, match="tasks"):
        Plan(objective="nothing", tasks=())


def test_models_are_frozen() -> None:
    task = make_task("a")
    with pytest.raises(ValidationError):
        task.title = "changed"  # type: ignore[misc]


def test_worker_result_attempt_starts_at_one() -> None:
    with pytest.raises(ValidationError, match="attempt"):
        WorkerResult(task_id="a", attempt=0, summary="done")


@pytest.mark.parametrize("decision", [Verdict.REVISE, Verdict.RETRY])
def test_non_accept_verdict_needs_reasons(decision: Verdict) -> None:
    with pytest.raises(ValidationError, match="needs at least one reason"):
        JudgeOutput(decision=decision)
    with pytest.raises(ValidationError, match="needs at least one reason"):
        JudgeVerdict(task_id="a", attempt=1, decision=decision)
    assert JudgeVerdict(task_id="a", attempt=1, decision=decision, reasons=("too short",)).reasons


def test_accept_verdict_without_reasons() -> None:
    assert JudgeVerdict(task_id="a", attempt=1, decision=Verdict.ACCEPT).reasons == ()


def test_judge_output_cannot_name_a_task_or_attempt() -> None:
    with pytest.raises(ValidationError, match="Extra inputs"):
        JudgeOutput.model_validate({"decision": "accept", "task_id": "other"})


def test_terminal_statuses() -> None:
    assert {status for status in TaskStatus if status.is_terminal} == {
        TaskStatus.SUCCEEDED,
        TaskStatus.ABANDONED,
    }
