from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from orchestrator.config import OrchestratorSettings


def test_defaults() -> None:
    settings = OrchestratorSettings(_env_file=None)
    assert settings.max_task_retries == 2
    assert settings.max_graph_steps == 50
    assert settings.worker_timeout_seconds == 30.0
    assert settings.planner_timeout_seconds == 60.0
    assert settings.planner_max_attempts == 2
    assert settings.synthesizer_max_attempts == 2
    assert settings.judge_max_attempts == 2
    assert settings.max_reassignments == 1
    assert settings.model_provider == "scripted"
    assert settings.model_base_url == "http://localhost:11434/v1"
    assert settings.model_name is None
    assert settings.model_api_key is None
    assert settings.model_request_timeout_seconds == 60.0
    assert settings.model_max_retries == 2
    assert settings.model_retry_base_delay_seconds == 1.0
    assert settings.model_response_format == "json_schema"


def test_reads_prefixed_environment_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORCH_MAX_TASK_RETRIES", "4")
    monkeypatch.setenv("ORCH_MAX_GRAPH_STEPS", "120")
    monkeypatch.setenv("ORCH_WORKER_TIMEOUT_SECONDS", "2.5")
    monkeypatch.setenv("ORCH_PLANNER_MAX_ATTEMPTS", "3")
    settings = OrchestratorSettings(_env_file=None)
    assert settings.max_task_retries == 4
    assert settings.max_graph_steps == 120
    assert settings.worker_timeout_seconds == 2.5
    assert settings.planner_max_attempts == 3


def test_unprefixed_variables_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_TASK_RETRIES", "9")
    assert OrchestratorSettings(_env_file=None).max_task_retries == 2


def test_reads_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("ORCH_MAX_GRAPH_STEPS=77\n", encoding="utf-8")
    assert OrchestratorSettings(_env_file=env_file).max_graph_steps == 77


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("ORCH_MAX_TASK_RETRIES", "-1"),
        ("ORCH_MAX_TASK_RETRIES", "11"),
        ("ORCH_MAX_TASK_RETRIES", "two"),
        ("ORCH_MAX_GRAPH_STEPS", "0"),
        ("ORCH_MAX_GRAPH_STEPS", "1001"),
        ("ORCH_WORKER_TIMEOUT_SECONDS", "0"),
        ("ORCH_WORKER_TIMEOUT_SECONDS", "-5"),
        ("ORCH_WORKER_TIMEOUT_SECONDS", "3601"),
        ("ORCH_PLANNER_TIMEOUT_SECONDS", "0"),
        ("ORCH_PLANNER_TIMEOUT_SECONDS", "3601"),
        ("ORCH_PLANNER_MAX_ATTEMPTS", "0"),
        ("ORCH_JUDGE_MAX_ATTEMPTS", "0"),
        ("ORCH_JUDGE_MAX_ATTEMPTS", "6"),
        ("ORCH_SYNTHESIZER_MAX_ATTEMPTS", "0"),
        ("ORCH_SYNTHESIZER_MAX_ATTEMPTS", "6"),
        ("ORCH_MAX_REASSIGNMENTS", "-1"),
        ("ORCH_MAX_REASSIGNMENTS", "6"),
        ("ORCH_MODEL_PROVIDER", "openai"),
        ("ORCH_MODEL_BASE_URL", "localhost:11434/v1"),
        ("ORCH_MODEL_BASE_URL", "ftp://example.test/v1"),
        ("ORCH_MODEL_BASE_URL", "http://"),
        ("ORCH_MODEL_NAME", ""),
        ("ORCH_MODEL_REQUEST_TIMEOUT_SECONDS", "0"),
        ("ORCH_MODEL_REQUEST_TIMEOUT_SECONDS", "3601"),
        ("ORCH_MODEL_MAX_RETRIES", "-1"),
        ("ORCH_MODEL_MAX_RETRIES", "11"),
        ("ORCH_MODEL_RETRY_BASE_DELAY_SECONDS", "-0.1"),
        ("ORCH_MODEL_RETRY_BASE_DELAY_SECONDS", "61"),
        ("ORCH_MODEL_RESPONSE_FORMAT", "xml"),
    ],
)
def test_rejects_invalid_values(monkeypatch: pytest.MonkeyPatch, variable: str, value: str) -> None:
    monkeypatch.setenv(variable, value)
    field = variable.removeprefix("ORCH_").lower()
    with pytest.raises(ValidationError, match=field):
        OrchestratorSettings(_env_file=None)


def test_openai_compatible_settings_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORCH_MODEL_PROVIDER", "openai_compatible")
    monkeypatch.setenv("ORCH_MODEL_BASE_URL", " https://api.example.test/v1/ ")
    monkeypatch.setenv("ORCH_MODEL_NAME", "gpt-test")
    monkeypatch.setenv("ORCH_MODEL_API_KEY", "sk-secret")
    monkeypatch.setenv("ORCH_MODEL_REQUEST_TIMEOUT_SECONDS", "12.5")
    monkeypatch.setenv("ORCH_MODEL_MAX_RETRIES", "4")
    monkeypatch.setenv("ORCH_MODEL_RETRY_BASE_DELAY_SECONDS", "0")
    monkeypatch.setenv("ORCH_MODEL_RESPONSE_FORMAT", "none")
    settings = OrchestratorSettings(_env_file=None)
    assert settings.model_provider == "openai_compatible"
    assert settings.model_base_url == "https://api.example.test/v1"
    assert settings.model_name == "gpt-test"
    assert settings.model_api_key == SecretStr("sk-secret")
    assert settings.model_request_timeout_seconds == 12.5
    assert settings.model_max_retries == 4
    assert settings.model_retry_base_delay_seconds == 0
    assert settings.model_response_format == "none"
    assert "sk-secret" not in repr(settings)


def test_openai_compatible_requires_a_model_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORCH_MODEL_PROVIDER", "openai_compatible")
    with pytest.raises(ValidationError, match="ORCH_MODEL_NAME"):
        OrchestratorSettings(_env_file=None)


def test_scripted_provider_needs_no_model_name() -> None:
    assert OrchestratorSettings(_env_file=None, model_provider="scripted").model_name is None


def test_settings_are_immutable() -> None:
    settings = OrchestratorSettings(_env_file=None)
    with pytest.raises(ValidationError):
        settings.max_task_retries = 5  # type: ignore[misc]
