"""Synthesizer node: which results reach the model, and which issues the report always carries.

States are built by hand so each case isolates one situation. The model is a ScriptedModel
(deterministic replay, not an LLM).
"""

import asyncio
import time
from typing import Any

import pytest
from pydantic import ValidationError

from orchestrator.config import OrchestratorSettings
from orchestrator.graph import build_graph, run_objective
from orchestrator.providers import Delayed, Role, ScriptedModel, ScriptedResponse
from orchestrator.schema import (
    Contribution,
    FailureKind,
    IssueKind,
    JudgeVerdict,
    PlannerFailure,
    PlannerFailureKind,
    ReviewFailure,
    RunOutcome,
    SynthesisOutput,
    TaskFailure,
    TaskStatus,
    Verdict,
    WorkerResult,
)
from orchestrator.state import OrchestratorState
from orchestrator.synthesis import SynthesizerNode, accepted_results, synthesize, task_issues
from orchestrator.synthesis.synthesizer import SynthesizerUpdate
from orchestrator.timeline import render_timeline
from tests.factories import make_plan, make_task

S = TaskStatus


def result(task_id: str, attempt: int = 1, summary: str | None = None) -> WorkerResult:
    return WorkerResult(
        task_id=task_id,
        attempt=attempt,
        summary=summary or f"{task_id} summary",
        data={"from": task_id},
    )


def verdict(task_id: str, attempt: int = 1, decision: Verdict = Verdict.ACCEPT) -> JudgeVerdict:
    reasons = () if decision is Verdict.ACCEPT else (f"{task_id} is wrong",)
    return JudgeVerdict(task_id=task_id, attempt=attempt, decision=decision, reasons=reasons)


def failure(task_id: str, attempt: int, message: str = "tool crashed") -> TaskFailure:
    return TaskFailure(
        task_id=task_id,
        attempt=attempt,
        kind=FailureKind.EXCEPTION,
        error_type="RuntimeError",
        message=message,
    )


def all_accepted_state() -> OrchestratorState:
    plan = make_plan([make_task("a"), make_task("b", "a")], objective="Answer the question")
    return {
        "objective": plan.objective,
        "plan": plan,
        "task_status": {"a": S.SUCCEEDED, "b": S.SUCCEEDED},
        "results": {"a": result("a"), "b": result("b", attempt=2)},
        "verdicts": {"a": verdict("a"), "b": verdict("b", attempt=2)},
    }


def mixed_state() -> OrchestratorState:
    """a accepted, b abandoned after a rejection, c blocked by b, d unreviewed."""
    plan = make_plan(
        [make_task("a"), make_task("b"), make_task("c", "b"), make_task("d")],
        objective="Mixed run",
    )
    return {
        "objective": plan.objective,
        "plan": plan,
        "task_status": {"a": S.SUCCEEDED, "b": S.ABANDONED, "c": S.PENDING, "d": S.SUCCEEDED},
        "results": {
            "a": result("a"),
            "b": result("b", attempt=2),
            "d": result("d", summary="d secret draft"),
        },
        "verdicts": {"a": verdict("a"), "b": verdict("b", attempt=2, decision=Verdict.REVISE)},
        "task_failures": [failure("b", 1)],
        "review_failures": [
            ReviewFailure(
                task_id="d",
                attempt=1,
                kind=FailureKind.TIMEOUT,
                error_type="TimeoutError",
                message="no verdict",
            )
        ],
    }


def summary_output(*task_ids: str, limitations: tuple[str, ...] = ()) -> dict[str, Any]:
    return {
        "summary": "the combined answer",
        "contributions": [{"task_id": t, "used_for": f"facts from {t}"} for t in task_ids],
        "limitations": list(limitations),
    }


def run(
    state: OrchestratorState,
    *responses: ScriptedResponse,
    timeout: float = 1.0,
    max_attempts: int = 1,
) -> tuple[SynthesizerUpdate, ScriptedModel]:
    model = ScriptedModel(responses, name="synthesizer")
    update = asyncio.run(
        synthesize(state, model=model, max_attempts=max_attempts, timeout_seconds=timeout)
    )
    return update, model


def issue_kinds(update: SynthesizerUpdate) -> list[tuple[IssueKind, str | None]]:
    return [(issue.kind, issue.task_id) for issue in update["final_report"].unresolved]


def test_all_accepted_results_make_a_complete_report() -> None:
    update, model = run(all_accepted_state(), summary_output("a", "b"))

    report = update["final_report"]
    assert report.outcome is RunOutcome.COMPLETE
    assert report.summary == "the combined answer"
    assert report.accepted == ("a", "b")
    assert [c.task_id for c in report.contributions] == ["a", "b"]
    assert report.unresolved == ()
    [call] = model.calls
    assert call.schema_name == "SynthesisOutput"
    prompt = call.messages[-1].content
    assert prompt.startswith("Objective:\nAnswer the question")
    assert "[a] Task a" in prompt
    assert '"summary": "b summary"' in prompt
    assert prompt.endswith("Unresolved:\nnone")
    [event] = update["trace"]
    assert event.event == "run_synthesized"
    assert event.detail["outcome"] == "complete"
    assert event.detail["model_called"] is True


def test_unresolved_tasks_are_reported_even_when_the_model_omits_them() -> None:
    update, _ = run(mixed_state(), summary_output("a"))

    report = update["final_report"]
    assert report.outcome is RunOutcome.PARTIAL
    assert report.accepted == ("a",)
    assert issue_kinds(update) == [
        (IssueKind.ABANDONED, "b"),
        (IssueKind.BLOCKED, "c"),
        (IssueKind.UNREVIEWED, "d"),
    ]
    abandoned, blocked, _ = report.unresolved
    assert abandoned.detail == "attempt 2 rejected by the judge (revise): b is wrong"
    assert blocked.detail == "not run: depends on abandoned b"


def test_only_accepted_results_reach_the_model() -> None:
    _, model = run(mixed_state(), summary_output("a"))

    prompt = model.calls[0].messages[-1].content
    assert '"summary": "a summary"' in prompt
    assert "d secret draft" not in prompt, "an unreviewed result must not be used"
    assert '"summary": "b summary"' not in prompt, "a rejected result must not be used"
    assert "- unreviewed [d]:" in prompt
    assert "- blocked [c]: not run: depends on abandoned b" in prompt


def test_model_limitations_are_appended_as_model_noted_issues() -> None:
    update, _ = run(all_accepted_state(), summary_output("a", limitations=("a and b disagree",)))

    report = update["final_report"]
    assert report.outcome is RunOutcome.PARTIAL
    [issue] = report.unresolved
    assert (issue.kind, issue.task_id, issue.detail) == (
        IssueKind.MODEL_NOTED,
        None,
        "a and b disagree",
    )


def test_no_plan_reports_the_planning_failure_without_calling_the_model() -> None:
    state: OrchestratorState = {
        "objective": "Impossible",
        "plan": None,
        "planner_failures": [
            PlannerFailure(
                attempt=1,
                kind=PlannerFailureKind.INVALID_PLAN,
                error_type="PlanValidationError",
                message="dependency cycle",
            )
        ],
    }
    update, model = run(state)

    report = update["final_report"]
    assert report.outcome is RunOutcome.FAILED
    assert report.summary is None
    [issue] = report.unresolved
    assert issue.kind is IssueKind.PLANNING_FAILED
    assert issue.detail == "no valid plan after 1 attempt(s); last: invalid_plan: dependency cycle"
    assert model.calls == []
    assert update["trace"][0].detail["model_called"] is False


def test_no_accepted_result_fails_the_run_without_calling_the_model() -> None:
    plan = make_plan([make_task("a"), make_task("b", "a")])
    state: OrchestratorState = {
        "objective": plan.objective,
        "plan": plan,
        "task_status": {"a": S.ABANDONED, "b": S.PENDING},
        "task_failures": [failure("a", 1), failure("a", 2, "still down")],
    }
    update, model = run(state)

    report = update["final_report"]
    assert report.outcome is RunOutcome.FAILED
    assert issue_kinds(update) == [(IssueKind.ABANDONED, "a"), (IssueKind.BLOCKED, "b")]
    assert report.unresolved[0].detail == "attempt 2 failed (exception, RuntimeError): still down"
    assert model.calls == []


def test_a_failure_after_a_rejection_is_the_reported_abandon_reason() -> None:
    state = mixed_state()
    state["task_failures"] = [failure("b", 3, "timed out on retry")]
    [abandoned] = [issue for issue in task_issues(state) if issue.task_id == "b"]
    assert abandoned.detail == "attempt 3 failed (exception, RuntimeError): timed out on retry"


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (RuntimeError("provider down"), "exception: RuntimeError: provider down"),
        ({"summary": ""}, "invalid_output: InvalidModelOutputError: "),
        ("not json", "invalid_output: InvalidModelOutputError: "),
        (summary_output("a", "zzz"), "contributions name tasks that were not accepted: zzz"),
        (summary_output("b"), "contributions name tasks that were not accepted: b"),
    ],
    ids=["exception", "schema", "json", "unknown-task", "rejected-task"],
)
def test_synthesis_failures_become_an_unresolved_issue(
    response: ScriptedResponse, expected: str
) -> None:
    update, _ = run(mixed_state(), response)

    report = update["final_report"]
    assert report.outcome is RunOutcome.PARTIAL
    assert report.summary is None
    assert report.contributions == ()
    assert report.accepted == ("a",)
    *task_level, last = report.unresolved
    assert len(task_level) == 3, "task issues are kept when synthesis fails"
    assert last.kind is IssueKind.SYNTHESIS_FAILED
    assert expected in last.detail


def test_slow_synthesis_times_out() -> None:
    started = time.perf_counter()
    update, _ = run(all_accepted_state(), Delayed(5.0, summary_output("a")), timeout=0.1)

    assert time.perf_counter() - started < 2.0
    [issue] = update["final_report"].unresolved
    assert (issue.kind, issue.detail) == (
        IssueKind.SYNTHESIS_FAILED,
        "no usable synthesis after 1 attempt(s); last: "
        "timeout: TimeoutError: no synthesis within 0.1s",
    )


def test_provider_raised_timeout_error_is_an_exception_not_a_timeout() -> None:
    update, _ = run(all_accepted_state(), TimeoutError("upstream gateway"))
    [issue] = update["final_report"].unresolved
    assert issue.detail.endswith("last: exception: TimeoutError: upstream gateway")


def test_accepted_results_require_an_accept_verdict_on_the_latest_attempt() -> None:
    state = all_accepted_state()
    state["verdicts"] = {"a": verdict("a"), "b": verdict("b", attempt=1)}
    assert [r.task_id for r in accepted_results(state)] == ["a"]


def test_duplicate_contributions_are_rejected() -> None:
    with pytest.raises(ValidationError, match="more than one contribution for: a"):
        SynthesisOutput(
            summary="x",
            contributions=(
                Contribution(task_id="a", used_for="one"),
                Contribution(task_id="a", used_for="two"),
            ),
        )


def test_node_rejects_non_positive_timeout() -> None:
    with pytest.raises(ValueError, match="positive"):
        SynthesizerNode(ScriptedModel([]), max_attempts=1, timeout_seconds=0)


def test_node_rejects_a_budget_without_attempts() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        SynthesizerNode(ScriptedModel([]), max_attempts=0, timeout_seconds=1)


def test_a_failed_attempt_is_retried_and_leaves_no_issue() -> None:
    update, model = run(
        all_accepted_state(),
        RuntimeError("provider down"),
        summary_output("a", "b"),
        max_attempts=2,
    )

    report = update["final_report"]
    assert report.outcome is RunOutcome.COMPLETE
    assert report.summary == "the combined answer"
    failed, synthesized = update["trace"]
    assert failed.event == "synthesis_failed"
    assert failed.detail == {
        "attempt": 1,
        "kind": "exception",
        "error_type": "RuntimeError",
        "message": "provider down",
    }
    assert synthesized.event == "run_synthesized"
    first, second = model.calls
    assert second.messages == first.messages, "there is no output to correct after an exception"


def test_unusable_output_is_sent_back_with_the_reasons() -> None:
    _, model = run(all_accepted_state(), summary_output("zzz"), summary_output("a"), max_attempts=2)

    first, second = model.calls
    assert second.messages[: len(first.messages)] == first.messages
    rejected, request = second.messages[len(first.messages) :]
    assert rejected.role is Role.ASSISTANT
    assert '"task_id":"zzz"' in rejected.content
    assert request.role is Role.USER
    assert "contributions name tasks that were not accepted: zzz" in request.content


def test_attempts_are_bounded_and_the_last_failure_is_reported() -> None:
    update, model = run(
        mixed_state(),
        Delayed(5.0, summary_output("a")),
        "not json",
        summary_output("a"),
        timeout=0.1,
        max_attempts=2,
    )

    report = update["final_report"]
    assert len(model.calls) == 2
    assert report.outcome is RunOutcome.PARTIAL
    assert report.summary is None
    assert [e.detail["kind"] for e in update["trace"][:-1]] == ["timeout", "invalid_output"]
    assert [kind for kind, _ in issue_kinds(update)].count(IssueKind.SYNTHESIS_FAILED) == 1
    assert report.unresolved[-1].detail.startswith(
        "no usable synthesis after 2 attempt(s); last: invalid_output: InvalidModelOutputError: "
    )


def test_timeline_shows_each_failed_attempt() -> None:
    state = all_accepted_state()
    recovered, _ = run(state, RuntimeError("down"), summary_output("a"), max_attempts=2)
    text = render_timeline({**state, **recovered})
    assert "synthesis attempt 1 FAILED (exception)" in text
    assert "why: RuntimeError: down" in text
    assert "final report built: outcome complete" in text

    failed, _ = run(state, RuntimeError("down"), RuntimeError("still down"), max_attempts=2)
    text = render_timeline({**state, **failed})
    assert "synthesis attempt 2 FAILED (exception)" in text
    assert "why: RuntimeError: still down" in text
    assert "final report built: outcome partial" in text


def test_graph_uses_the_attempts_from_the_settings() -> None:
    plan = make_plan([make_task("a")])
    synthesizer = ScriptedModel([RuntimeError("down"), summary_output("a")])
    settings = OrchestratorSettings(_env_file=None, synthesizer_max_attempts=1)
    graph = build_graph(
        ScriptedModel([plan.model_dump()]),
        settings,
        worker_model=ScriptedModel([{"summary": "done", "data": {}}]),
        judge_model=ScriptedModel([{"decision": "accept", "reasons": []}]),
        synthesizer_model=synthesizer,
    )
    state = asyncio.run(run_objective(graph, plan.objective, settings)).state

    assert state["final_report"].outcome is RunOutcome.PARTIAL
    assert synthesizer.remaining == 1
