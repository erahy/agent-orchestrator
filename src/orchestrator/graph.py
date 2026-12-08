"""Graph assembly.

```
START -> planner -> scheduler --(Send, one per ready task)--> worker --> judge --+
                        ^                                                       |
                        +-------------------------------------------------------+
                    scheduler --(nothing ready)--> synthesizer --> END
```

The judge reviews each new result; the scheduler applies the retry budget to failed attempts and
rejected results; the synthesizer combines the accepted results into a ``FinalReport``. Planner
reassignment is not implemented. Only this module and :mod:`orchestrator.state` import LangGraph.
"""

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send

from orchestrator.config import OrchestratorSettings
from orchestrator.judge.judge import NODE_NAME as JUDGE_NODE
from orchestrator.judge.judge import JudgeNode
from orchestrator.planning.planner import NODE_NAME as PLANNER_NODE
from orchestrator.planning.planner import PlannerNode
from orchestrator.providers.base import StructuredModel
from orchestrator.state import OrchestratorState
from orchestrator.synthesis.synthesizer import NODE_NAME as SYNTHESIZER_NODE
from orchestrator.synthesis.synthesizer import SynthesizerNode
from orchestrator.workers.scheduler import NODE_NAME as SCHEDULER_NODE
from orchestrator.workers.scheduler import SchedulerNode, dispatch_payloads
from orchestrator.workers.worker import NODE_NAME as WORKER_NODE
from orchestrator.workers.worker import WorkerInput, WorkerNode

type OrchestratorGraph = CompiledStateGraph[
    OrchestratorState, None, OrchestratorState, OrchestratorState
]


def build_graph(
    planner_model: StructuredModel,
    settings: OrchestratorSettings,
    *,
    worker_model: StructuredModel | None = None,
    judge_model: StructuredModel | None = None,
    synthesizer_model: StructuredModel | None = None,
) -> OrchestratorGraph:
    """Compile the orchestration graph.

    ``worker_model``, ``judge_model`` and ``synthesizer_model`` default to ``planner_model``. With a
    :class:`ScriptedModel`, pass separate keyed worker and judge models
    (``ScriptedModel.keyed(..., key=task_script_key)``) so concurrent calls replay
    deterministically.
    """
    builder = StateGraph(OrchestratorState)
    builder.add_node(
        PLANNER_NODE,
        PlannerNode(planner_model, max_attempts=settings.planner_max_attempts),
    )
    builder.add_node(SCHEDULER_NODE, SchedulerNode(max_task_retries=settings.max_task_retries))
    builder.add_node(
        WORKER_NODE,
        WorkerNode(
            planner_model if worker_model is None else worker_model,
            timeout_seconds=settings.worker_timeout_seconds,
        ),
        input_schema=WorkerInput,
    )
    builder.add_node(
        JUDGE_NODE,
        JudgeNode(
            planner_model if judge_model is None else judge_model,
            timeout_seconds=settings.judge_timeout_seconds,
        ),
    )
    builder.add_node(
        SYNTHESIZER_NODE,
        SynthesizerNode(
            planner_model if synthesizer_model is None else synthesizer_model,
            timeout_seconds=settings.synthesizer_timeout_seconds,
        ),
    )
    builder.add_edge(START, PLANNER_NODE)
    builder.add_edge(PLANNER_NODE, SCHEDULER_NODE)
    builder.add_conditional_edges(
        SCHEDULER_NODE, route_ready_tasks, [WORKER_NODE, SYNTHESIZER_NODE]
    )
    builder.add_edge(WORKER_NODE, JUDGE_NODE)
    builder.add_edge(JUDGE_NODE, SCHEDULER_NODE)
    builder.add_edge(SYNTHESIZER_NODE, END)
    return builder.compile()


def route_ready_tasks(state: OrchestratorState) -> list[Send] | str:
    """Fan out one worker per task the scheduler just dispatched, or go to the synthesizer."""
    payloads = dispatch_payloads(state)
    if not payloads:
        return SYNTHESIZER_NODE
    return [Send(WORKER_NODE, payload) for payload in payloads]


def run_config(settings: OrchestratorSettings) -> RunnableConfig:
    """Per-run config; ``recursion_limit`` bounds the total supersteps of one run."""
    return {"recursion_limit": settings.max_graph_steps}
