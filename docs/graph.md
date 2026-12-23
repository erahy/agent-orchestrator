# Orchestration graph

The diagram below is the graph that `orchestrator.graph.build_graph` compiles, as LangGraph draws
it (`get_graph().draw_mermaid()`). It is generated, not hand-drawn:

```powershell
.venv\Scripts\python -m orchestrator.tracing.graph_doc   # rewrites the mermaid block below
```

`tests/test_graph_doc.py` fails when the compiled graph and this block differ, so a change to the
nodes or edges fails the test suite until the diagram is regenerated. Only the block is generated;
the explanations under it are written by hand and need a look whenever the diagram changes.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	planner(planner)
	scheduler(scheduler)
	reassign(reassign)
	worker(worker)
	judge(judge)
	synthesizer(synthesizer)
	__end__([<p>__end__</p>]):::last
	__start__ --> planner;
	judge --> scheduler;
	planner --> scheduler;
	reassign --> scheduler;
	scheduler -.-> reassign;
	scheduler -.-> synthesizer;
	scheduler -.-> worker;
	worker --> judge;
	synthesizer --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

Solid arrows are fixed edges. Dotted arrows are the three targets of the one conditional edge
leaving the scheduler; which of them is taken is decided by `route_ready_tasks` after every
scheduler pass.

## Nodes

| Node | What it does | Module |
|---|---|---|
| `planner` | Asks the model for a `Plan`, validates schema and dependency graph, re-asks up to `ORCH_PLANNER_MAX_ATTEMPTS`. Runs once. | `planning/planner.py` |
| `scheduler` | The only place that decides what happens next. Applies the retry budget to failed attempts and rejected results (`retrying` or `abandoned`), checks the reassignment budget, marks every ready task `running`. Calls no model. | `workers/scheduler.py` |
| `worker` | One attempt of one task under `ORCH_WORKER_TIMEOUT_SECONDS`. An exception, a timeout or invalid output becomes a `TaskFailure`; it never raises. | `workers/worker.py` |
| `judge` | Reviews every new result of the worker step concurrently and records `accept`, `revise` or `retry`. A failed call is asked again up to `ORCH_JUDGE_MAX_ATTEMPTS`. It does not change task statuses. | `judge/judge.py` |
| `reassign` | Asks the planner's model for one replacement task per abandoned task that awaits one, inserts it into the plan and re-points the dependants. | `planning/reassignment.py` |
| `synthesizer` | Combines the accepted results into the `FinalReport` and lists what is unresolved. A failed call is asked again up to `ORCH_SYNTHESIZER_MAX_ATTEMPTS`. Runs once. | `synthesis/synthesizer.py` |

## Edges

- `__start__ --> planner --> scheduler`: every run starts by planning. When planning fails there
  is no plan, the scheduler has nothing to dispatch and the run goes straight to the synthesizer,
  which reports the failure.
- `scheduler -.-> worker`: the fan-out. The router returns one `Send("worker", payload)` per task
  the scheduler just marked `running`, so the single `worker` box stands for as many parallel
  worker invocations as there are ready tasks in that step, each with its own payload (task,
  attempt number, upstream results, judge feedback on a revision). The diagram cannot show the
  multiplicity; the trace can (`task_dispatched` events of one scheduler pass).
- `worker --> judge --> scheduler`: the judge runs once after all workers of the step have
  finished, then the scheduler decides again. This loop is where retries happen: a failed attempt
  or a rejected result comes back to the scheduler, which dispatches the task again or abandons
  it.
- `scheduler -.-> reassign` and `reassign --> scheduler`: taken when nothing was dispatched in
  this pass and an abandoned task still has reassignment budget (`ORCH_MAX_REASSIGNMENTS`, the
  edge is never taken when it is 0). The next scheduler pass sees the extended plan and dispatches
  the replacement.
- `scheduler -.-> synthesizer --> __end__`: taken when nothing is ready and nothing awaits
  reassignment, which is how every run ends.

`ORCH_MAX_GRAPH_STEPS` (LangGraph's recursion limit) bounds the number of steps through these
loops. The decisions behind this shape are in [ADR 0002](adr/0002-worker-execution.md) (scheduler
and fan-out), [ADR 0003](adr/0003-judge-and-retries.md) (judge and retries),
[ADR 0004](adr/0004-synthesizer.md) (synthesizer) and
[ADR 0006](adr/0006-planner-reassignment.md) (reassignment).
