"""Mermaid diagram of the compiled graph, and the entry point that keeps ``docs/graph.md`` in sync.

``python -m orchestrator.tracing.graph_doc`` (run from the repository root) replaces the
```` ```mermaid ```` block of ``docs/graph.md`` with the diagram of the graph that
:func:`orchestrator.graph.build_graph` compiles today; the text around the block is left as it
is. ``tests/test_graph_doc.py`` fails when the two differ.
"""

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from orchestrator.config import OrchestratorSettings
from orchestrator.graph import OrchestratorGraph, build_graph
from orchestrator.providers.scripted import ScriptedModel

DEFAULT_DOC_PATH: Final = Path("docs/graph.md")

_MERMAID_BLOCK: Final = re.compile(r"(?<=```mermaid\n).*?(?=^```$)", re.DOTALL | re.MULTILINE)


class GraphDocError(Exception):
    """The graph document does not contain exactly one ```` ```mermaid ```` block."""


def render_mermaid(graph: OrchestratorGraph) -> str:
    """Mermaid flowchart source of a compiled graph, with ``\\n`` line endings and one trailing
    newline. Nothing is rendered or fetched; this is LangGraph's own text output."""
    return normalize_newlines(graph.get_graph().draw_mermaid()).rstrip("\n") + "\n"


def documented_graph() -> OrchestratorGraph:
    """The graph ``docs/graph.md`` describes: default settings (``ORCH_*`` variables and ``.env``
    ignored) and a model that is never called. Nodes and edges do not depend on either."""
    settings = OrchestratorSettings(_env_file=None, model_provider="scripted", max_reassignments=1)
    return build_graph(ScriptedModel([], name="unused"), settings)


def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def mermaid_block(document: str) -> str:
    """The content of the document's only ```` ```mermaid ```` block, line endings normalized.

    Raises:
        GraphDocError: the document has no such block, or more than one.
    """
    blocks: list[str] = _MERMAID_BLOCK.findall(normalize_newlines(document))
    if len(blocks) != 1:
        raise GraphDocError(f"expected exactly one mermaid block, found {len(blocks)}")
    return blocks[0]


def replace_mermaid_block(document: str, diagram: str) -> str:
    """``document`` with its only ```` ```mermaid ```` block holding ``diagram`` (``\\n`` line
    endings throughout).

    Raises:
        GraphDocError: the document has no such block, or more than one.
    """
    normalized = normalize_newlines(document)
    mermaid_block(normalized)
    return _MERMAID_BLOCK.sub(lambda _: diagram, normalized)


def main(argv: Sequence[str] | None = None) -> int:
    """Rewrite the Mermaid block of the graph document; exit code 1 when it has no such block."""
    parser = argparse.ArgumentParser(
        prog="python -m orchestrator.tracing.graph_doc",
        description="Update the Mermaid diagram in docs/graph.md from the compiled graph.",
    )
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=DEFAULT_DOC_PATH,
        help="document to update (default: docs/graph.md under the current directory)",
    )
    path: Path = parser.parse_args(argv).path
    try:
        current = path.read_bytes().decode("utf-8")
        updated = replace_mermaid_block(current, render_mermaid(documented_graph()))
    except (OSError, GraphDocError) as error:
        print(f"{path}: {error}", file=sys.stderr)
        return 1
    if updated == normalize_newlines(current):
        print(f"{path} is up to date")
        return 0
    path.write_text(updated, encoding="utf-8", newline="\n")
    print(f"{path} updated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
