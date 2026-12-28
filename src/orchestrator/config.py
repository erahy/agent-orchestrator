"""Runtime settings, read from ``ORCH_*`` environment variables (and an optional ``.env``)."""

from typing import Literal, Self
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ModelProviderName = Literal["scripted", "openai_compatible"]
"""Providers that exist: ``scripted`` (deterministic replay, built in code with its scripts) and
``openai_compatible`` (any ``/chat/completions`` endpoint, such as Ollama or OpenAI)."""

ResponseFormatMode = Literal["json_schema", "json_object", "none"]
"""How an OpenAI-compatible request asks for JSON: a ``json_schema`` response format carrying the
schema, the looser ``json_object`` mode, or no ``response_format`` field at all. The schema is in
the prompt in every mode."""


class OrchestratorSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ORCH_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    max_task_retries: int = Field(
        default=2,
        ge=0,
        le=10,
        description="Retries allowed per task after its first attempt.",
    )
    max_graph_steps: int = Field(
        default=50,
        ge=1,
        le=1000,
        description="LangGraph recursion limit: the hard cap on supersteps in one run.",
    )
    worker_timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        le=3600,
        description="Wall-clock budget for one worker attempt.",
    )
    judge_timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        le=3600,
        description="Wall-clock budget for one judge call: one try at reviewing one worker result.",
    )
    judge_max_attempts: int = Field(
        default=2,
        ge=1,
        le=5,
        description="Judge model calls per worker result, including re-asks after a failed review.",
    )
    synthesizer_timeout_seconds: float = Field(
        default=60.0,
        gt=0,
        le=3600,
        description="Wall-clock budget for one synthesis attempt.",
    )
    synthesizer_max_attempts: int = Field(
        default=2,
        ge=1,
        le=5,
        description="Synthesizer model calls per run, including re-asks after a failed synthesis.",
    )
    planner_timeout_seconds: float = Field(
        default=60.0,
        gt=0,
        le=3600,
        description="Wall-clock budget for one planner call: one plan attempt or one replacement.",
    )
    planner_max_attempts: int = Field(
        default=2,
        ge=1,
        le=5,
        description=(
            "Planner model calls for the plan, and for each replacement task, including re-asks "
            "after a failed or rejected answer."
        ),
    )
    max_reassignments: int = Field(
        default=1,
        ge=0,
        le=5,
        description=(
            "Replacement tasks the planner may add for one originally planned task after it is "
            "abandoned (counted along the whole line of replacements); 0 disables reassignment."
        ),
    )
    max_tool_calls: int = Field(
        default=5,
        ge=1,
        le=20,
        description=(
            "Tool calls one worker attempt may request (refused ones included); the next request "
            "then asks for the final output."
        ),
    )
    model_provider: ModelProviderName = Field(
        default="scripted",
        description="Which StructuredModel implementation to use.",
    )
    model_base_url: str = Field(
        default="http://localhost:11434/v1",
        description="Base URL of an OpenAI-compatible API; /chat/completions is appended.",
    )
    model_name: str | None = Field(
        default=None,
        min_length=1,
        description="Model sent in each request; required for the openai_compatible provider.",
    )
    model_api_key: SecretStr | None = Field(
        default=None,
        description="Bearer token, sent only when set. Not needed for a local Ollama server.",
    )
    model_request_timeout_seconds: float = Field(
        default=60.0,
        gt=0,
        le=3600,
        description="Timeout of one HTTP request to the model endpoint.",
    )
    model_max_retries: int = Field(
        default=2,
        ge=0,
        le=10,
        description="Extra HTTP attempts after a 429, a 5xx or a transport error.",
    )
    model_retry_base_delay_seconds: float = Field(
        default=1.0,
        ge=0,
        le=60,
        description="First backoff delay; it doubles on every further retry.",
    )
    model_response_format: ResponseFormatMode = Field(
        default="json_schema",
        description="response_format sent with OpenAI-compatible requests.",
    )

    @field_validator("model_base_url")
    @classmethod
    def _check_base_url(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        parts = urlsplit(value)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ValueError("must be an absolute http:// or https:// URL")
        return value

    @model_validator(mode="after")
    def _check_provider_settings(self) -> Self:
        if self.model_provider == "openai_compatible" and self.model_name is None:
            raise ValueError("model_name (ORCH_MODEL_NAME) is required for openai_compatible")
        return self
