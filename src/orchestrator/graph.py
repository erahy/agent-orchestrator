"""Graph assembly.

```
START -> planner -> scheduler --(Send, one per ready task)--> worker --> judge --+
                     ^  ^                                                       |
                     |  +-------------------------------------------------------+
                     +-- reassign <--(an abandoned task awaits reassignment)-- scheduler
                    scheduler --(nothing ready)--> synthesizer --> END
```

The judge reviews each new result; the scheduler applies the retry budget to failed attempts and
rejected results and decides whether an abandoned task is handed to the planner for one
replacement (``reassign``); the synthesizer combines the accepted results into a
``FinalReport``. Only this module and :mod:`orchestrator.state` import LangGraph.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send

from orchestrator.config import OrchestratorSettings
from orchestrator.judge.judge import NODE_NAME as JUDGE_NODE
from orchestrator.judge.judge import JudgeNode
from orchestrator.observability import log_context
from orchestrator.planning.planner import NODE_NAME as PLANNER_NODE
from orchestrator.planning.planner import PlannerNode
from orchestrator.planning.reassignment import NODE_NAME as REASSIGN_NODE
from orchestrator.planning.reassignment import ReassignNode
from orchestrator.providers.base import StructuredModel
from orchestrator.schema import StopReason
from orchestrator.state import OrchestratorState
from orchestrator.synthesis.synthesizer import NODE_NAME as SYNTHESIZER_NODE
from orchestrator.synthesis.synthesizer import SynthesizerNode
from orchestrator.tools import ToolRegistry
from orchestrator.workers.scheduler import NODE_NAME as SCHEDULER_NODE
from orchestrator.workers.scheduler import SchedulerNode, awaits_reassignment, dispatch_payloads
from orchestrator.workers.worker import NODE_NAME as WORKER_NODE
from orchestrator.workers.worker import WorkerInput, WorkerNode

type OrchestratorGraph = CompiledStateGraph[
    OrchestratorState, None, OrchestratorState, OrchestratorState
]


@dataclass(frozen=True)
class GraphRun:
    """The state a run left behind."""

    state: OrchestratorState
    stopped: StopReason | None = None
    """Why the run ended early; ``state`` is then the state after the last completed step.
    ``None`` when the graph ran to its end."""


def build_graph(
    planner_model: StructuredModel,
    settings: OrchestratorSettings,
    *,
    worker_model: StructuredModel | None = None,
    judge_model: StructuredModel | None = None,
    synthesizer_model: StructuredModel | None = None,
    tools: ToolRegistry | None = None,
) -> OrchestratorGraph:
    """Compile the orchestration graph.

    ``planner_model`` also writes replacement tasks in the ``reassign`` node (when
    ``settings.max_reassignments`` is above 0). ``worker_model``, ``judge_model`` and
    ``synthesizer_model`` default to ``planner_model``. With a
    :class:`ScriptedModel`, pass separate keyed worker and judge models
    (``ScriptedModel.keyed(..., key=task_script_key)``) so concurrent calls replay
    deterministically.

    ``tools`` turns tool use on (ADR 0010): plans and replacement tasks may only name these
    tools, and workers whose task lists one of them can call it, up to ``settings.max_tool_calls``
    times per attempt. Without it, tool names stay plain text in the prompts.
    """
    builder = StateGraph(OrchestratorState)
    builder.add_node(
        PLANNER_NODE,
        PlannerNode(
            planner_model,
            max_attempts=settings.planner_max_attempts,
            timeout_seconds=settings.planner_timeout_seconds,
            tools=tools,
        ),
    )
    builder.add_node(
        SCHEDULER_NODE,
        SchedulerNode(
            max_task_retries=settings.max_task_retries,
            max_reassignments=settings.max_reassignments,
        ),
    )
    builder.add_node(
        REASSIGN_NODE,
        ReassignNode(
            planner_model,
            max_attempts=settings.planner_max_attempts,
            timeout_seconds=settings.planner_timeout_seconds,
            tools=tools,
        ),
    )
    builder.add_node(
        WORKER_NODE,
        WorkerNode(
            planner_model if worker_model is None else worker_model,
            timeout_seconds=settings.worker_timeout_seconds,
            tools=tools,
            max_tool_calls=settings.max_tool_calls,
        ),
        input_schema=WorkerInput,
    )
    builder.add_node(
        JUDGE_NODE,
        JudgeNode(
            planner_model if judge_model is None else judge_model,
            max_attempts=settings.judge_max_attempts,
            timeout_seconds=settings.judge_timeout_seconds,
        ),
    )
    builder.add_node(
        SYNTHESIZER_NODE,
        SynthesizerNode(
            planner_model if synthesizer_model is None else synthesizer_model,
            max_attempts=settings.synthesizer_max_attempts,
            timeout_seconds=settings.synthesizer_timeout_seconds,
        ),
    )
    builder.add_edge(START, PLANNER_NODE)
    builder.add_edge(PLANNER_NODE, SCHEDULER_NODE)
    reassignment_enabled = settings.max_reassignments > 0

    def route(state: OrchestratorState) -> list[Send] | str:
        return route_ready_tasks(state, reassignment_enabled=reassignment_enabled)

    builder.add_conditional_edges(
        SCHEDULER_NODE, route, [WORKER_NODE, REASSIGN_NODE, SYNTHESIZER_NODE]
    )
    builder.add_edge(REASSIGN_NODE, SCHEDULER_NODE)
    builder.add_edge(WORKER_NODE, JUDGE_NODE)
    builder.add_edge(JUDGE_NODE, SCHEDULER_NODE)
    builder.add_edge(SYNTHESIZER_NODE, END)
    return builder.compile()


def route_ready_tasks(
    state: OrchestratorState, *, reassignment_enabled: bool = False
) -> list[Send] | str:
    """Fan out one worker per task the scheduler just dispatched; else go to ``reassign`` when an
    abandoned task awaits a replacement; else to the synthesizer."""
    payloads = dispatch_payloads(state)
    if payloads:
        return [Send(WORKER_NODE, payload) for payload in payloads]
    if reassignment_enabled and awaits_reassignment(state):
        return REASSIGN_NODE
    return SYNTHESIZER_NODE


def run_config(settings: OrchestratorSettings) -> RunnableConfig:
    """Per-run config; ``recursion_limit`` bounds the total supersteps of one run."""
    return {"recursion_limit": settings.max_graph_steps}


async def run_objective(
    graph: OrchestratorGraph,
    objective: str,
    settings: OrchestratorSettings,
    *,
    on_step: Callable[[OrchestratorState], None] | None = None,
) -> GraphRun:
    """Run ``objective`` to the end or to the step limit, keeping the state in both cases.

    ``graph.ainvoke`` raises ``GraphRecursionError`` at the limit and the work done so far is
    lost with it; following the state after each step keeps it. Every run gets a random
    ``run_id``, kept in the state and on the run's log lines.

    A cancelled run raises ``CancelledError`` like any other coroutine and returns nothing. Pass
    ``on_step`` to keep its work: it receives the initial state and then the state after each
    completed step.
    """
    run_id = uuid4().hex[:12]
    state = OrchestratorState(objective=objective, run_id=run_id)
    config = run_config(settings)
    with log_context(run_id=run_id):
        if on_step is not None:
            on_step(state)
        try:
            # LangGraph streams the input back before the first step; that is not a step.
            echoed = False
            async for values in graph.astream(state, config=config, stream_mode="values"):
                state = cast(OrchestratorState, values)
                if on_step is not None and echoed:
                    on_step(state)
                echoed = True
        except GraphRecursionError:
            return GraphRun(state, stopped=StopReason.STEP_LIMIT)
    return GraphRun(state)
