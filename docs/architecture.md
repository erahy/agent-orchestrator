# Architecture

What the state of a run holds, how one failing task moves through it, and which module does each step. The nodes
and edges themselves are in [graph.md](graph.md), the reasons in the [decision records](adr/).

## The state

Every node reads the shared state and returns only what it changes. Workers of one step run at the same time, so each
key they write has a rule for merging ([ADR 0001](adr/0001-architecture-and-state-design.md)).

| Key | Holds | Written by | Merged by |
| --- | --- | --- | --- |
| `objective` | What the user asked for | the caller | replaced |
| `run_id` | The id on every log line of the run | the caller | replaced |
| `plan` | The tasks and what each depends on | `planner`, `reassign` | replaced |
| `task_status` | The status of each task | every node except `judge` and `synthesizer` | task id |
| `results` | The latest output of each task | `worker` | task id, highest attempt wins |
| `task_failures` | Every failed attempt, with its cause | `worker` | appended |
| `planner_failures` | Every failed planning call | `planner` | appended |
| `verdicts` | The judge's decision on the latest reviewed output | `judge` | task id, highest attempt wins |
| `review_failures` | Every result the judge could not review | `judge` | appended |
| `reassignments` | Every replacement of an abandoned task, accepted or not | `scheduler`, `reassign` | appended |
| `trace` | What happened, in order | every node | appended |
| `final_report` | The answer and what is unresolved | `synthesizer` | replaced |

Two different results for the same attempt of a task are an error, not a race that one of them wins.

## The status of a task

```mermaid
stateDiagram-v2
    [*] --> pending: planned
    pending --> running: dependencies accepted
    running --> succeeded: valid output
    running --> failed: exception, timeout or invalid output
    failed --> retrying: attempts left
    failed --> abandoned: none left
    succeeded --> retrying: rejected, attempts left
    succeeded --> abandoned: rejected, none left
    retrying --> running
    abandoned --> [*]
    succeeded --> [*]: accepted
```

- Only the scheduler decides what a failure or a rejection leads to. A worker reports `succeeded` or `failed`, and
  the judge writes a verdict beside the result without touching the status.
- `succeeded` therefore means "there is valid output", not "it was accepted". Dependants wait for the verdict.
- `retrying` and the `running` after it are normally written in the same scheduler pass. A task is seen waiting in
  `retrying` only while another one is being reassigned.
- Failures and rejections share one budget: `ORCH_MAX_TASK_RETRIES` attempts after the first.

## One failing task, step by step

This is the task `prices` in the recovery scenario of the demo (`python -m orchestrator.demo`), which has two retries
and one reassignment. Each row is the state after one step of the graph. `quotes` is the replacement, and `compare`
needs the prices. The other tasks of the plan run alongside and are left out. A test runs the demo and compares
every row.

| Step | Node | `prices` | Failures of `prices` | `quotes` | `compare` | `compare` waits on |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `planner` | pending | 0 | - | pending | figures, prices |
| 2 | `scheduler` | running | 0 | - | pending | figures, prices |
| 3 | `worker` | failed | 1 | - | pending | figures, prices |
| 4 | `judge` | failed | 1 | - | pending | figures, prices |
| 5 | `scheduler` | running | 1 | - | pending | figures, prices |
| 6 | `worker` | failed | 2 | - | pending | figures, prices |
| 7 | `judge` | failed | 2 | - | pending | figures, prices |
| 8 | `scheduler` | running | 2 | - | pending | figures, prices |
| 9 | `worker` | failed | 3 | - | pending | figures, prices |
| 10 | `judge` | failed | 3 | - | pending | figures, prices |
| 11 | `scheduler` | abandoned | 3 | - | pending | figures, prices |
| 12 | `reassign` | abandoned | 3 | pending | pending | figures, quotes |
| 13 | `scheduler` | abandoned | 3 | running | pending | figures, quotes |
| 14 | `worker` | abandoned | 3 | succeeded | pending | figures, quotes |
| 15 | `judge` | abandoned | 3 | accepted | pending | figures, quotes |
| 16 | `scheduler` | abandoned | 3 | accepted | running | figures, quotes |
| 17 | `worker` | abandoned | 3 | accepted | succeeded | figures, quotes |
| 18 | `judge` | abandoned | 3 | accepted | accepted | figures, quotes |
| 19 | `scheduler` | abandoned | 3 | accepted | accepted | figures, quotes |
| 20 | `synthesizer` | abandoned | 3 | accepted | accepted | figures, quotes |

"accepted" stands for the status `succeeded` with an `accept` verdict on that attempt.

- **Detected** (3, 6, 9): the worker's own deadline cancels the call. The timeout becomes a `TaskFailure` with the
  attempt and the cause; nothing is raised, so the other workers of the step keep their results.
- **Retried** (5, 8): the scheduler finds a failed attempt and budget left, and sends the task again.
- **Given up** (11): three attempts are used. The scheduler dispatches nothing in this pass, which routes the graph to
  `reassign`.
- **Replaced** (12): the planner gets the failure history and writes one new task. `prices` stays in the plan as
  abandoned, and `compare` now depends on `quotes`.
- **Judged** (15): the replacement is reviewed like any other result. Only then does `compare` start (16).
- **Reported** (20): the final report uses the accepted results and names the replacement.

Had `quotes` failed too, the budget of one replacement would be spent: `compare` stays `pending`, is reported as
blocked, and the run ends `partial`. That is the demo's `--scenario unrecovered`.

## Why a run always ends

| Loop | Bound |
| --- | --- |
| Asking the planner, the judge or the synthesizer again after an unusable reply | `ORCH_PLANNER_MAX_ATTEMPTS`, `ORCH_JUDGE_MAX_ATTEMPTS`, `ORCH_SYNTHESIZER_MAX_ATTEMPTS` |
| Tool calls within one attempt | `ORCH_MAX_TOOL_CALLS` |
| Attempts of one task | `ORCH_MAX_TASK_RETRIES` |
| Replacements for one planned task, including replacements of replacements | `ORCH_MAX_REASSIGNMENTS` |
| Steps of the whole graph, as a last resort | `ORCH_MAX_GRAPH_STEPS` |

Every model call also has a deadline of its own.

## Modules

A test compares the "Uses" column with the imports in `src/orchestrator`, so it is the real dependency graph. It has
no cycles.

| Module | Does | Uses | Decisions |
| --- | --- | --- | --- |
| `config` | Settings from the environment, validated | nothing | |
| `schema` | Every model that models, nodes and traces exchange | nothing | [0001](adr/0001-architecture-and-state-design.md) |
| `observability` | Log lines that carry run, node, task and attempt | nothing | [0009](adr/0009-structured-logging.md) |
| `tools` | The tool registry, calculator and date calculator | nothing | [0010](adr/0010-worker-tools.md) |
| `state` | The shared state and its merge rules | `schema` | [0001](adr/0001-architecture-and-state-design.md) |
| `providers` | The model protocol, the scripted model, the HTTP client | `config` | [0005](adr/0005-openai-compatible-provider.md) |
| `planning` | The `planner` and `reassign` nodes, dependency rules | `observability`, `providers`, `schema`, `state`, `tools` | [0006](adr/0006-planner-reassignment.md) |
| `workers` | The `scheduler` and `worker` nodes | `observability`, `planning`, `providers`, `schema`, `state`, `tools` | [0002](adr/0002-worker-execution.md), [0010](adr/0010-worker-tools.md) |
| `judge` | The `judge` node | `observability`, `providers`, `schema`, `state`, `workers` | [0003](adr/0003-judge-and-retries.md) |
| `synthesis` | The `synthesizer` node and the final report | `observability`, `planning`, `providers`, `schema`, `state` | [0004](adr/0004-synthesizer.md) |
| `graph` | Connects the nodes and runs an objective | `config`, `judge`, `observability`, `planning`, `providers`, `schema`, `state`, `synthesis`, `tools`, `workers` | [0001](adr/0001-architecture-and-state-design.md) |
| `timeline` | A run as plain text | `judge`, `schema`, `state`, `workers` | |
| `tracing` | `run.json`, and the generated graph diagram | `config`, `graph`, `providers`, `schema`, `state` | [0007](adr/0007-run-trace-export-and-graph-doc.md) |
| `cli` | The `run` and `show` commands | `config`, `graph`, `observability`, `providers`, `schema`, `state`, `timeline`, `tools`, `tracing` | [0008](adr/0008-run-command.md) |
| `demo_scenarios` | The scripted replies of the failure demo | `providers` | [0006](adr/0006-planner-reassignment.md) |
| `demo` | Runs a scenario and prints it | `config`, `demo_scenarios`, `graph`, `providers`, `state`, `timeline`, `tools`, `tracing`, `workers` | |

The nodes know a model only as a `StructuredModel`, so the scripted model and the HTTP client are interchangeable, and
each role can have its own.
