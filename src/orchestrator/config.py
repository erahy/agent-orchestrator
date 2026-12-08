"""Runtime settings, read from ``ORCH_*`` environment variables (and an optional ``.env``)."""

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ModelProviderName = Literal["scripted"]
"""Providers that exist. A real vendor provider is added here when it is implemented."""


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
        description="Wall-clock budget for the judge's review of one worker result.",
    )
    synthesizer_timeout_seconds: float = Field(
        default=60.0,
        gt=0,
        le=3600,
        description="Wall-clock budget for the final synthesis call.",
    )
    planner_max_attempts: int = Field(
        default=2,
        ge=1,
        le=5,
        description="Planner model calls per run, including re-asks after a rejected plan.",
    )
    model_provider: ModelProviderName = Field(
        default="scripted",
        description="Which StructuredModel implementation to use.",
    )
