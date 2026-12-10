"""Builds the configured :class:`StructuredModel` from settings."""

import asyncio

import httpx

from orchestrator.config import OrchestratorSettings
from orchestrator.providers.base import StructuredModel
from orchestrator.providers.openai_compatible import OpenAICompatibleModel, Sleep


def build_model(
    settings: OrchestratorSettings,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    sleep: Sleep = asyncio.sleep,
) -> StructuredModel:
    """The model selected by ``ORCH_MODEL_PROVIDER``.

    ``scripted`` cannot be built from settings: a :class:`ScriptedModel` needs its scripts, so it
    is constructed in code (tests, ``orchestrator.demo``). ``transport`` and ``sleep`` are passed to
    the HTTP provider (tests use ``httpx.MockTransport`` and a sleep that does not wait).
    """
    match settings.model_provider:
        case "openai_compatible":
            return OpenAICompatibleModel.from_settings(settings, transport=transport, sleep=sleep)
        case "scripted":
            raise ValueError(
                "the scripted provider replays scripts and is built in code with ScriptedModel; "
                "set ORCH_MODEL_PROVIDER=openai_compatible to build a model from settings"
            )
