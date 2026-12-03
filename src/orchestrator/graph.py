"""Graph assembly. Today the graph is ``START -> planner -> END``."""

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from orchestrator.config import OrchestratorSettings
from orchestrator.planning.planner import NODE_NAME as PLANNER_NODE
from orchestrator.planning.planner import PlannerNode
from orchestrator.providers.base import StructuredModel
from orchestrator.state import OrchestratorState

type OrchestratorGraph = CompiledStateGraph[
    OrchestratorState, None, OrchestratorState, OrchestratorState
]


def build_graph(
    planner_model: StructuredModel, settings: OrchestratorSettings
) -> OrchestratorGraph:
    builder = StateGraph(OrchestratorState)
    builder.add_node(
        PLANNER_NODE,
        PlannerNode(planner_model, max_attempts=settings.planner_max_attempts),
    )
    builder.add_edge(START, PLANNER_NODE)
    builder.add_edge(PLANNER_NODE, END)
    return builder.compile()


def run_config(settings: OrchestratorSettings) -> RunnableConfig:
    """Per-run config; ``recursion_limit`` bounds the total supersteps of one run."""
    return {"recursion_limit": settings.max_graph_steps}
