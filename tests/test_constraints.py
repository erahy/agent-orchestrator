"""constraints.txt against the dependencies it pins and the places that must install with it."""

import re
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

REPO = Path(__file__).resolve().parents[1]


def read(name: str) -> str:
    return (REPO / name).read_text(encoding="utf-8")


def test_every_direct_dependency_is_pinned_within_its_range() -> None:
    lines = [line for line in read("constraints.txt").splitlines() if not line.startswith("#")]
    pins = dict(line.split("==") for line in lines)
    pins = {canonicalize_name(name): version for name, version in pins.items()}
    assert len(pins) == len(lines)

    project = tomllib.loads(read("pyproject.toml"))["project"]
    groups = [project["dependencies"], *project["optional-dependencies"].values()]
    for requirement in (Requirement(text) for group in groups for text in group):
        version = pins.get(canonicalize_name(requirement.name))
        assert version is not None, requirement
        assert requirement.specifier.contains(version), (requirement, version)


@pytest.mark.parametrize("name", ["README.md", ".github/workflows/ci.yml", "Dockerfile"])
def test_the_project_is_only_installed_with_the_pins(name: str) -> None:
    installs = re.findall(r"^.*\bpip install .*$", read(name), re.MULTILINE)
    assert installs
    for command in installs:
        assert re.search(r"-c \S*constraints\.txt", command), command
