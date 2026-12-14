"""The Mermaid diagram of the compiled graph and the committed ``docs/graph.md``."""

from pathlib import Path

import pytest

from orchestrator.config import OrchestratorSettings
from orchestrator.graph import build_graph
from orchestrator.providers import ScriptedModel
from orchestrator.tracing.graph_doc import (
    GraphDocError,
    documented_graph,
    main,
    mermaid_block,
    render_mermaid,
    replace_mermaid_block,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GRAPH_DOC = REPO_ROOT / "docs" / "graph.md"

NODES = ("planner", "scheduler", "worker", "judge", "reassign", "synthesizer")


def test_docs_graph_md_matches_the_compiled_graph() -> None:
    documented = mermaid_block(GRAPH_DOC.read_bytes().decode("utf-8"))

    assert documented == render_mermaid(documented_graph()), (
        "docs/graph.md does not show the graph that build_graph() compiles. Regenerate the "
        "diagram with `python -m orchestrator.tracing.graph_doc` (from the repository root), "
        "then update the node and edge explanations in docs/graph.md if they changed."
    )


def test_docs_graph_md_explains_every_node() -> None:
    text = GRAPH_DOC.read_text(encoding="utf-8")
    explanation = text[text.index("## Nodes") :]

    assert [node for node in NODES if f"`{node}`" not in explanation] == []
    assert "Send(" in explanation


def test_render_mermaid_shows_the_real_nodes_and_edges() -> None:
    diagram = render_mermaid(documented_graph())

    lines = [line.strip() for line in diagram.splitlines()]
    assert "graph TD;" in lines
    for node in NODES:
        assert f"{node}({node})" in lines
    edges = {line for line in lines if "-->" in line or "-.->" in line}
    assert edges == {
        "__start__ --> planner;",
        "planner --> scheduler;",
        "scheduler -.-> worker;",
        "scheduler -.-> reassign;",
        "scheduler -.-> synthesizer;",
        "worker --> judge;",
        "judge --> scheduler;",
        "reassign --> scheduler;",
        "synthesizer --> __end__;",
    }
    assert "\r" not in diagram
    assert diagram.endswith("\n")
    assert not diagram.endswith("\n\n")


def test_diagram_does_not_depend_on_settings() -> None:
    settings = OrchestratorSettings(
        _env_file=None, max_reassignments=0, max_task_retries=0, max_graph_steps=5
    )
    graph = build_graph(ScriptedModel([]), settings)

    assert render_mermaid(graph) == render_mermaid(documented_graph())


def test_mermaid_block_ignores_crlf_line_endings() -> None:
    lf = "# Title\n\n```mermaid\ngraph TD;\n\ta --> b;\n```\n\nText.\n"

    assert mermaid_block(lf) == "graph TD;\n\ta --> b;\n"
    assert mermaid_block(lf.replace("\n", "\r\n")) == mermaid_block(lf)


def test_committed_doc_passes_the_check_when_checked_out_with_crlf() -> None:
    as_crlf = GRAPH_DOC.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")

    assert mermaid_block(as_crlf.decode("utf-8")) == render_mermaid(documented_graph())


@pytest.mark.parametrize(
    "document",
    [
        "# No diagram\n",
        "```text\ngraph TD;\n```\n",
        "```mermaid\na\n```\n\n```mermaid\nb\n```\n",
        "```mermaid\nnever closed\n",
    ],
)
def test_document_must_have_exactly_one_mermaid_block(document: str) -> None:
    with pytest.raises(GraphDocError, match=r"expected exactly one mermaid block, found [02]"):
        mermaid_block(document)
    with pytest.raises(GraphDocError):
        replace_mermaid_block(document, "graph TD;\n")


def test_replace_keeps_the_text_around_the_block() -> None:
    document = "# Title\r\n\r\n```mermaid\r\nold\r\n```\r\n\r\nExplained by hand.\r\n"

    updated = replace_mermaid_block(document, "graph TD;\n\ta --> b;\n")

    assert updated == "# Title\n\n```mermaid\ngraph TD;\n\ta --> b;\n```\n\nExplained by hand.\n"


def test_entry_point_regenerates_a_stale_document(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "graph.md"
    path.write_bytes(
        b"# Graph\r\n\r\n```mermaid\r\ngraph TD;\r\n\tstale --> diagram;\r\n```\r\n\r\nNotes.\r\n"
    )

    assert main([str(path)]) == 0

    assert capsys.readouterr().out.strip() == f"{path} updated"
    raw = path.read_bytes()
    assert b"\r" not in raw
    text = raw.decode("utf-8")
    assert mermaid_block(text) == render_mermaid(documented_graph())
    assert text.startswith("# Graph\n\n```mermaid\n")
    assert text.endswith("```\n\nNotes.\n")

    assert main([str(path)]) == 0
    assert capsys.readouterr().out.strip() == f"{path} is up to date"
    assert path.read_bytes() == raw


def test_entry_point_reports_the_committed_doc_as_up_to_date(
    capsys: pytest.CaptureFixture[str],
) -> None:
    before = GRAPH_DOC.read_bytes()

    assert main([str(GRAPH_DOC)]) == 0

    assert "is up to date" in capsys.readouterr().out
    assert GRAPH_DOC.read_bytes() == before


def test_entry_point_fails_on_a_document_without_a_block(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "graph.md"
    path.write_text("# No diagram here\n", encoding="utf-8")

    assert main([str(path)]) == 1
    assert main([str(tmp_path / "absent.md")]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "expected exactly one mermaid block, found 0" in captured.err
    assert path.read_text(encoding="utf-8") == "# No diagram here\n"
