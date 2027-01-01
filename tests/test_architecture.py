"""docs/architecture.md against the code and a real run of the failure demo."""

import ast
import asyncio
import re
from graphlib import TopologicalSorter
from pathlib import Path
from typing import cast

from orchestrator.config import OrchestratorSettings
from orchestrator.demo import demo_graph, demo_settings
from orchestrator.demo_scenarios import RECOVERY
from orchestrator.graph import run_config
from orchestrator.schema import TaskStatus, Verdict
from orchestrator.state import OrchestratorState

REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "src" / "orchestrator"
TEXT = (REPO / "docs" / "architecture.md").read_text(encoding="utf-8")


def section(heading: str) -> str:
    return TEXT.split(f"\n## {heading}\n")[1].split("\n## ")[0]


def rows(heading: str) -> list[list[str]]:
    """The cells of the section's table, without its two header lines."""
    lines = [line for line in section(heading).splitlines() if line.startswith("|")]
    return [[cell.strip(" `") for cell in line.strip("|").split("|")] for line in lines[2:]]


def imported_modules() -> dict[str, set[str]]:
    """The top-level modules of ``orchestrator`` that each one imports, itself left out."""
    graph: dict[str, set[str]] = {}
    for path in PACKAGE.rglob("*.py"):
        module = path.relative_to(PACKAGE).parts[0].removesuffix(".py")
        names: set[str] = set()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                assert node.level == 0, f"{path} uses a relative import, which this test skips"
                names |= {f"{node.module}.{alias.name}" for alias in node.names}
            elif isinstance(node, ast.Import):
                names |= {alias.name for alias in node.names}
        uses = {name.split(".")[1] for name in names if name.startswith("orchestrator.")}
        graph.setdefault(module, set()).update(uses - {module})
    # The package itself and the `python -m` entry point are not modules of the design.
    return {name: uses for name, uses in graph.items() if name not in ("__init__", "__main__")}


def test_the_module_table_is_the_import_graph_and_has_no_cycle() -> None:
    graph = imported_modules()
    assert {row[0]: set(re.findall(r"\w+", row[2])) - {"nothing"} for row in rows("Modules")} == (
        graph
    )
    TopologicalSorter(graph).prepare()


def test_the_state_table_lists_every_key() -> None:
    assert [row[0] for row in rows("The state")] == list(OrchestratorState.__annotations__)


def test_the_status_diagram_shows_every_status() -> None:
    drawn = re.findall(r"^    (\w+) --> (\w+)", section("The status of a task"), re.MULTILINE)
    assert {status for edge in drawn for status in edge} == {status.value for status in TaskStatus}


def test_the_bounds_are_settings() -> None:
    named = set(re.findall(r"ORCH_(\w+)", TEXT))
    assert named <= {field.upper() for field in OrchestratorSettings.model_fields}


def describe(state: OrchestratorState, task_id: str) -> str:
    status = state["task_status"].get(task_id)
    verdict = state.get("verdicts", {}).get(task_id)
    if status is None:
        return "-"
    if status is TaskStatus.SUCCEEDED and verdict is not None:
        assert verdict.decision is Verdict.ACCEPT
        assert verdict.attempt == state["results"][task_id].attempt
        return "accepted"
    return status.value


async def demo_steps() -> list[list[str]]:
    """One row per step of the recovery demo, in the columns of the document."""
    settings = demo_settings()
    steps: list[list[str]] = []
    nodes: set[str] = set()
    async for mode, chunk in demo_graph(settings).astream(
        {"objective": RECOVERY.objective},
        config=run_config(settings),
        stream_mode=["updates", "values"],
    ):
        if mode == "updates":
            nodes |= set(chunk)
            continue
        if not nodes:
            continue  # The input, which LangGraph streams back before the first step.
        state = cast(OrchestratorState, chunk)
        plan = state["plan"]
        assert plan is not None
        [compare] = [task for task in plan.tasks if task.id == "compare"]
        failures = [f for f in state.get("task_failures", []) if f.task_id == "prices"]
        [node] = nodes
        steps.append(
            [
                str(len(steps) + 1),
                node,
                describe(state, "prices"),
                str(len(failures)),
                describe(state, "quotes"),
                describe(state, "compare"),
                ", ".join(compare.depends_on),
            ]
        )
        nodes = set()
    return steps


def test_the_walkthrough_is_what_the_demo_does() -> None:
    assert rows("One failing task, step by step") == asyncio.run(demo_steps())
