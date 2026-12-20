"""Domain models shared by the planner, workers, judge and synthesizer.

All models are frozen and reject unknown fields. Rejecting extras makes model output that drifts
from the contract fail loudly, and it yields JSON schemas with ``additionalProperties: false``,
which vendor structured-output modes require.

Graph-level plan checks (unknown dependencies, self-dependencies, cycles, duplicate task ids)
live in :mod:`orchestrator.planning.dependencies`, not here, so a schema-valid but
structurally broken plan can still be represented and reported precisely.
"""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    field_validator,
    model_validator,
)

TaskId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")]
NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def utc_now() -> datetime:
    return datetime.now(UTC)


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TaskStatus(StrEnum):
    """Lifecycle of one task.

    ``pending -> running -> succeeded | failed``; a failed task becomes ``retrying`` (scheduled
    for another attempt, then ``running`` again) or ``abandoned`` (no further attempts).
    ``succeeded`` and ``abandoned`` are terminal.
    """

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    RETRYING = "retrying"
    ABANDONED = "abandoned"

    @property
    def is_terminal(self) -> bool:
        return self in (TaskStatus.SUCCEEDED, TaskStatus.ABANDONED)


class Task(_Model):
    id: TaskId
    title: NonEmptyStr
    instructions: NonEmptyStr
    depends_on: tuple[TaskId, ...] = ()
    required_tools: tuple[NonEmptyStr, ...] = Field(
        default=(), description="Tools the worker for this task may call; it gets no others."
    )
    context_keys: tuple[NonEmptyStr, ...] = Field(
        default=(), description="Keys of shared context (e.g. upstream results) the worker needs."
    )

    @field_validator("depends_on", "required_tools", "context_keys")
    @classmethod
    def _no_duplicate_entries(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        duplicates = sorted({value for value in values if values.count(value) > 1})
        if duplicates:
            raise ValueError(f"duplicate entries: {', '.join(duplicates)}")
        return values


class Plan(_Model):
    objective: NonEmptyStr
    tasks: tuple[Task, ...] = Field(min_length=1)


class WorkerOutput(_Model):
    """What a worker's model must return for one task.

    The orchestrator turns it into a :class:`WorkerResult` by adding the task id and attempt,
    so the model cannot misattribute its output to another task or attempt.
    """

    summary: NonEmptyStr
    data: dict[str, JsonValue] = Field(default_factory=dict)


class ToolCall(_Model):
    """A request from a worker's model to run one tool."""

    tool: NonEmptyStr
    arguments: dict[str, JsonValue] = Field(default_factory=dict)


class WorkerTurn(_Model):
    """One reply of a worker that may use tools: exactly one of a tool call or the final output.

    Workers whose task has no usable tool ask for a :class:`WorkerOutput` directly (ADR 0010).
    """

    tool_call: ToolCall | None = Field(
        default=None, description="Set to run one tool; its result comes back in the next message."
    )
    output: WorkerOutput | None = Field(
        default=None, description="Set when the task is done; ends the attempt."
    )

    @model_validator(mode="after")
    def _exactly_one(self) -> Self:
        if (self.tool_call is None) == (self.output is None):
            raise ValueError("set exactly one of tool_call or output")
        return self


class WorkerResult(_Model):
    """Accepted structured output of one worker attempt.

    ``task_id`` and ``attempt`` are set by the orchestrator, not by the model.
    """

    task_id: TaskId
    attempt: int = Field(ge=1)
    summary: NonEmptyStr
    data: dict[str, JsonValue] = Field(default_factory=dict)


class FailureKind(StrEnum):
    EXCEPTION = "exception"
    TIMEOUT = "timeout"
    INVALID_OUTPUT = "invalid_output"


class TaskFailure(_Model):
    task_id: TaskId
    attempt: int = Field(ge=1)
    kind: FailureKind
    error_type: NonEmptyStr = Field(description="Exception class name, e.g. 'TimeoutError'.")
    message: str
    timestamp: datetime = Field(default_factory=utc_now)


class PlannerFailureKind(StrEnum):
    EXCEPTION = "exception"
    TIMEOUT = "timeout"
    """The call outlived the planner's own deadline and was cancelled."""
    INVALID_OUTPUT = "invalid_output"
    """The model's response did not validate against the Plan schema."""
    INVALID_PLAN = "invalid_plan"
    """The response was a schema-valid Plan whose dependency graph is broken."""


class PlannerFailure(_Model):
    attempt: int = Field(ge=1)
    kind: PlannerFailureKind
    error_type: NonEmptyStr
    message: str
    details: tuple[str, ...] = ()
    timestamp: datetime = Field(default_factory=utc_now)


class Verdict(StrEnum):
    ACCEPT = "accept"
    REVISE = "revise"
    """Run the task again with the judge's reasons as feedback."""
    RETRY = "retry"
    """Run the task again unchanged (e.g. the attempt looks transiently broken)."""


class JudgeOutput(_Model):
    """What the judge's model must return for one worker result.

    The orchestrator turns it into a :class:`JudgeVerdict` by adding the task id and attempt, so
    the model cannot attach its verdict to another task or attempt.
    """

    decision: Verdict
    reasons: tuple[NonEmptyStr, ...] = ()

    @model_validator(mode="after")
    def _reasons_required_unless_accepted(self) -> Self:
        if self.decision is not Verdict.ACCEPT and not self.reasons:
            raise ValueError(f"a '{self.decision}' verdict needs at least one reason")
        return self


class JudgeVerdict(JudgeOutput):
    """The judge's decision on one worker attempt; ``task_id`` and ``attempt`` are set by the
    orchestrator."""

    task_id: TaskId
    attempt: int = Field(ge=1)


class ReviewFailure(_Model):
    """The judge could not review a result (provider error, timeout or invalid verdict).

    The result is kept, but marked unreviewed: see docs/adr/0003-judge-and-retries.md.
    """

    task_id: TaskId
    attempt: int = Field(ge=1, description="The worker attempt that was being reviewed.")
    kind: FailureKind
    error_type: NonEmptyStr
    message: str
    timestamp: datetime = Field(default_factory=utc_now)


class TraceEvent(_Model):
    node: NonEmptyStr
    event: NonEmptyStr
    task_id: TaskId | None = None
    detail: dict[str, JsonValue] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=utc_now)


class Reassignment(_Model):
    """What happened when the planner was asked to replace one abandoned task.

    Written by the orchestrator, never by a model: the planner's model only returns the
    replacement :class:`Task`. Exactly one of ``replacement_id`` and ``failure`` is set.
    """

    abandoned_id: TaskId
    origin_id: TaskId = Field(
        description="The originally planned task this line of replacements started from."
    )
    reason: NonEmptyStr = Field(description="Why the abandoned task was given up.")
    replacement_id: TaskId | None = None
    failure: NonEmptyStr | None = Field(
        default=None, description="Why no replacement was accepted."
    )
    timestamp: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _exactly_one_outcome(self) -> Self:
        if (self.replacement_id is None) == (self.failure is None):
            raise ValueError("set exactly one of replacement_id and failure")
        return self

    @property
    def accepted(self) -> bool:
        return self.replacement_id is not None


class Contribution(_Model):
    """How one accepted task's result was used in the final answer."""

    task_id: TaskId
    used_for: NonEmptyStr


class SynthesisOutput(_Model):
    """What the synthesizer's model must return: the combined answer and its own caveats.

    The orchestrator wraps it in a :class:`FinalReport` and adds the unresolved issues it can
    determine itself (abandoned, blocked and unreviewed tasks), so the model cannot drop them.
    """

    summary: NonEmptyStr
    contributions: tuple[Contribution, ...] = ()
    limitations: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Gaps, conflicts between results, or doubts the final answer carries.",
    )

    @field_validator("contributions")
    @classmethod
    def _one_contribution_per_task(
        cls, contributions: tuple[Contribution, ...]
    ) -> tuple[Contribution, ...]:
        ids = [contribution.task_id for contribution in contributions]
        duplicates = sorted({task_id for task_id in ids if ids.count(task_id) > 1})
        if duplicates:
            raise ValueError(f"more than one contribution for: {', '.join(duplicates)}")
        return contributions


class IssueKind(StrEnum):
    PLANNING_FAILED = "planning_failed"
    ABANDONED = "abandoned"
    BLOCKED = "blocked"
    UNREVIEWED = "unreviewed"
    NOT_FINISHED = "not_finished"
    """The run ended with the task neither terminal nor blocked (should not happen)."""
    SYNTHESIS_FAILED = "synthesis_failed"
    MODEL_NOTED = "model_noted"
    """A limitation the synthesizer's model reported about the combined answer."""


class UnresolvedIssue(_Model):
    kind: IssueKind
    task_id: TaskId | None = None
    detail: NonEmptyStr


class StopReason(StrEnum):
    """Why a run ended before the graph did."""

    STEP_LIMIT = "step_limit"
    """The run used up ``ORCH_MAX_GRAPH_STEPS``."""
    INTERRUPTED = "interrupted"
    """The run was cancelled, for example with Ctrl+C."""


class RunOutcome(StrEnum):
    COMPLETE = "complete"
    """Every task's result (or its accepted replacement's) was accepted and the synthesis
    succeeded."""
    PARTIAL = "partial"
    """Some results were accepted, but tasks or the synthesis are unresolved."""
    FAILED = "failed"
    """No result was accepted (or there was no plan); there is nothing to synthesize."""


class FinalReport(_Model):
    objective: NonEmptyStr
    outcome: RunOutcome
    summary: str | None = Field(
        default=None, description="The model's combined answer; None when synthesis did not run."
    )
    accepted: tuple[TaskId, ...] = ()
    contributions: tuple[Contribution, ...] = ()
    unresolved: tuple[UnresolvedIssue, ...] = ()
    reassignments: tuple[Reassignment, ...] = Field(
        default=(), description="Every planner reassignment of an abandoned task, in run order."
    )
