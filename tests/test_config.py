from pathlib import Path

import pytest
from pydantic import ValidationError

from orchestrator.config import OrchestratorSettings


def test_defaults() -> None:
    settings = OrchestratorSettings(_env_file=None)
    assert settings.max_task_retries == 2
    assert settings.max_graph_steps == 50
    assert settings.worker_timeout_seconds == 30.0
    assert settings.planner_max_attempts == 2
    assert settings.model_provider == "scripted"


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
        ("ORCH_PLANNER_MAX_ATTEMPTS", "0"),
        ("ORCH_MODEL_PROVIDER", "openai"),
    ],
)
def test_rejects_invalid_values(monkeypatch: pytest.MonkeyPatch, variable: str, value: str) -> None:
    monkeypatch.setenv(variable, value)
    field = variable.removeprefix("ORCH_").lower()
    with pytest.raises(ValidationError, match=field):
        OrchestratorSettings(_env_file=None)


def test_settings_are_immutable() -> None:
    settings = OrchestratorSettings(_env_file=None)
    with pytest.raises(ValidationError):
        settings.max_task_retries = 5  # type: ignore[misc]
