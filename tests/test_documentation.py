"""What the README, the changelog and .env.example promise, against the code."""

import re
import tomllib
from pathlib import Path

import pytest

import orchestrator
from orchestrator.config import OrchestratorSettings

REPO = Path(__file__).resolve().parents[1]


def read(name: str) -> str:
    return (REPO / name).read_text(encoding="utf-8")


def test_the_env_example_names_every_setting_with_its_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines = re.findall(r"^(# )?(ORCH_\w+)=(.*)$", read(".env.example"), re.MULTILINE)
    assert {name for _, name, _ in lines} == {
        f"ORCH_{field.upper()}" for field in OrchestratorSettings.model_fields
    }

    defaults = OrchestratorSettings(_env_file=None)
    for commented, name, value in lines:
        if not commented:
            monkeypatch.setenv(name, value)
    assert OrchestratorSettings(_env_file=None) == defaults


def test_the_readme_example_prints_what_its_comments_say(
    capsys: pytest.CaptureFixture[str],
) -> None:
    [example] = [
        block
        for block in re.findall(r"```python\n(.*?)```", read("README.md"), re.DOTALL)
        if "ScriptedModel.keyed" in block
    ]
    exec(compile(example, "README.md", "exec"), {"__name__": "readme"})

    assert capsys.readouterr().out.splitlines()[1:] == [
        "2",
        "[('outline', 1, <FailureKind.TIMEOUT: 'timeout'>), "
        "('outline', 2, <FailureKind.TIMEOUT: 'timeout'>)]",
        "partial ('research',)",
        "abandoned outline attempt 2 failed (timeout, TimeoutError): no response within 1s",
        "blocked write not run: depends on abandoned outline",
    ]


@pytest.mark.parametrize(
    "name", ["README.md", "CHANGELOG.md", "docs/architecture.md", "docs/graph.md"]
)
def test_links_to_files_and_sections_exist(name: str) -> None:
    text = read(name)
    prose = re.sub(r"^```.*?^```$", "", text, flags=re.DOTALL | re.MULTILINE)
    sections = {
        re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
        for heading in re.findall(r"^#+ (.+)$", prose, re.MULTILINE)
    }
    for target in re.findall(r"\]\(([^)]+)\)", prose):
        if target.startswith("https://"):
            continue
        path, _, section = target.partition("#")
        if path:
            assert ((REPO / name).parent / path).exists(), target
        else:
            assert re.sub(r"\s+", "", section) in sections, target


def test_the_package_version_is_stated_once() -> None:
    project = tomllib.loads(read("pyproject.toml"))["project"]
    assert project["version"] == orchestrator.__version__
