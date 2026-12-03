import os

import pytest

from orchestrator.config import OrchestratorSettings


@pytest.fixture(autouse=True)
def _isolate_orch_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep ORCH_* variables from the developer's shell out of every test."""
    for name in list(os.environ):
        if name.upper().startswith("ORCH_"):
            monkeypatch.delenv(name)


@pytest.fixture
def settings() -> OrchestratorSettings:
    """Default settings, ignoring any local .env file."""
    return OrchestratorSettings(_env_file=None)
