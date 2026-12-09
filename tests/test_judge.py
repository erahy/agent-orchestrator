"""The judge node in isolation: what it reviews, how it records verdicts and review failures."""

import asyncio
import time

import pytest

from orchestrator.judge import JudgeNode, judge_messages, results_to_review, review_result
from orchestrator.providers import Delayed, ScriptedModel, ScriptedResponse
from orchestrator.schema import (
    FailureKind,
    JudgeVerdict,
    ReviewFailure,
    TaskStatus,
    Verdict,
    WorkerResult,
)
from orchestrator.state import OrchestratorState
from orchestrator.workers import task_script_key
from tests.factories import make_plan, make_task

S = TaskStatus
PLAN = make_plan([make_task("a"), make_task("b"), make_task("c", "a")], objective="Write a report")


def result(task_id: str, attempt: int = 1) -> WorkerResult:
    return WorkerResult(
        task_id=task_id, attempt=attempt, summary=f"{task_id} done", data={"n": attempt}
    )


def judge(scripts: dict[str, list[ScriptedResponse]]) -> ScriptedModel:
    return ScriptedModel.keyed(scripts, key=task_script_key, name="judge")


def state(**overrides: object) -> OrchestratorState:
    base = OrchestratorState(
        objective="Write a report",
        plan=PLAN,
        task_status={"a": S.SUCCEEDED, "b": S.SUCCEEDED, "c": S.PENDING},
        results={"a": result("a"), "b": result("b")},
    )
    base.update(overrides)  # type: ignore[typeddict-item]
    return base


def test_reviews_only_unjudged_latest_results_of_succeeded_tasks() -> None:
    current = state(
        task_status={"a": S.SUCCEEDED, "b": S.SUCCEEDED, "c": S.FAILED},
        results={"a": result("a", 2), "b": result("b")},
        verdicts={
            "a": JudgeVerdict(task_id="a", attempt=1, decision=Verdict.REVISE, reasons=("x",)),
            "b": JudgeVerdict(task_id="b", attempt=1, decision=Verdict.ACCEPT),
        },
    )
    assert [r.task_id for r in results_to_review(current)] == ["a"]

    failed_review = ReviewFailure(
        task_id="a", attempt=2, kind=FailureKind.TIMEOUT, error_type="TimeoutError", message=""
    )
    assert results_to_review({**current, "review_failures": [failed_review]}) == []
    assert results_to_review(OrchestratorState(objective="x")) == []


def test_prompt_shows_the_task_the_result_and_its_dependents() -> None:
    system, user = judge_messages(PLAN, PLAN.tasks[0], result("a"))
    assert "accept" in system.content
    assert "revise" in system.content
    assert user.content.startswith("Task id: a\n")
    assert "Write a report" in user.content
    assert "Tasks that depend on this result: c" in user.content
    assert '"summary": "a done"' in user.content
    assert task_script_key([system, user], "JudgeOutput") == "a"


def test_verdict_gets_task_id_and_attempt_from_the_orchestrator() -> None:
    model = judge({"a": [{"decision": "revise", "reasons": ["add sources"]}]})
    outcome = asyncio.run(review_result(PLAN, result("a", 3), model=model, timeout_seconds=1))
    assert outcome == JudgeVerdict(
        task_id="a", attempt=3, decision=Verdict.REVISE, reasons=("add sources",)
    )
    assert model.calls[0].schema_name == "JudgeOutput"


@pytest.mark.parametrize(
    ("response", "kind", "error_type"),
    [
        (RuntimeError("judge down"), FailureKind.EXCEPTION, "RuntimeError"),
        ({"decision": "revise"}, FailureKind.INVALID_OUTPUT, "InvalidModelOutputError"),
        ({"decision": "maybe"}, FailureKind.INVALID_OUTPUT, "InvalidModelOutputError"),
        (Delayed(5.0, {"decision": "accept"}), FailureKind.TIMEOUT, "TimeoutError"),
    ],
)
def test_review_problems_become_review_failures(
    response: ScriptedResponse, kind: FailureKind, error_type: str
) -> None:
    model = judge({"a": [response]})
    outcome = asyncio.run(review_result(PLAN, result("a"), model=model, timeout_seconds=0.05))
    assert isinstance(outcome, ReviewFailure)
    assert (outcome.task_id, outcome.attempt, outcome.kind, outcome.error_type) == (
        "a",
        1,
        kind,
        error_type,
    )


def test_node_reviews_concurrently_and_records_every_outcome() -> None:
    model = judge(
        {
            "a": [Delayed(0.2, {"decision": "accept"})],
            "b": [Delayed(0.2, RuntimeError("judge down"))],
        }
    )
    node = JudgeNode(model, timeout_seconds=1.0)

    started = time.perf_counter()
    update = asyncio.run(node(state()))
    elapsed = time.perf_counter() - started

    assert elapsed < 0.35, "two 0.2 s reviews must overlap"
    assert update["verdicts"] == {
        "a": JudgeVerdict(task_id="a", attempt=1, decision=Verdict.ACCEPT)
    }
    [failure] = update["review_failures"]
    assert (failure.task_id, failure.kind) == ("b", FailureKind.EXCEPTION)
    assert [(e.event, e.task_id) for e in update["trace"]] == [
        ("result_accepted", "a"),
        ("review_failed", "b"),
    ]
    assert update["trace"][1].detail["message"] == "judge down"


def test_node_with_nothing_to_review_calls_no_model() -> None:
    model = judge({})
    update = asyncio.run(JudgeNode(model, timeout_seconds=1.0)(state(task_status={})))
    assert update == {"verdicts": {}, "review_failures": [], "trace": []}
    assert model.calls == []


def test_timeout_must_be_positive() -> None:
    with pytest.raises(ValueError, match="positive"):
        JudgeNode(judge({}), timeout_seconds=0)
