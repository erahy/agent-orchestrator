# ADR 0007: Run trace export and a generated graph diagram

- Status: accepted
- Date: 2026-12-14

## Context

A finished run leaves everything worth knowing in the graph state: the plan as it ended up, task
statuses, results, failures, verdicts, reassignments, the trace events and the final report. Until
now that state lived only in the process that ran the graph; the demo printed a timeline and the
rest was gone. Inspecting a run afterwards, attaching it to a bug report or comparing two runs
needs a file.

The graph itself was documented by an ASCII sketch in `graph.py` and prose in the README, both
written by hand, so nothing would notice an edge being added (as `reassign` was in ADR 0006)
without the description being updated.

## Decisions

### 1. `run.json` mirrors the state, one field per state key

`RunTrace` (`orchestrator.tracing.export`) has exactly the keys of `OrchestratorState` plus
`schema_version`, and reuses the domain models from `orchestrator.schema` for their values. A test
asserts the two key sets are equal, so a new state key cannot be forgotten in the export.

Considered and rejected:

- A separate, flattened export format (one record per task with its attempts). It reads well, but
  it is a second model to keep in step with the first, and the round trip
  `load(write(state)) == build(state)` would no longer be a plain equality. A reader that wants a
  per-task view can build it from the trace, as `render_timeline` does.
- Exporting only the trace events. The trace carries most of the story, but not the results'
  data, the final plan or the report.
- Dumping the state with LangGraph's checkpoint serializer. Its format belongs to LangGraph, is
  not versioned by this project and is not meant to be read by people.

`results` and `verdicts` hold the latest attempt per task because that is what the state holds
(ADR 0001, 0003); earlier attempts are in `trace` and `task_failures`. The export does not
reconstruct more than the run recorded.

### 2. An integer `schema_version`, checked before anything else, no migration

`schema_version` is `1`. `load_run_trace` reads the JSON, checks that it is an object, then checks
the version, and only then validates the rest. An unknown version raises
`UnsupportedRunTraceVersionError` whatever else the file contains, so a file from a newer layout
is reported as "version 2, this code reads 1" and not as a list of unrelated field errors.
Everything else that is wrong with a file (not UTF-8, not JSON, not an object, a field that does
not validate, an unknown key) raises `MalformedRunTraceError` with the field paths. Both derive
from `RunTraceError`. A file that cannot be opened raises the usual `OSError`; wrapping it would
hide the difference between "no such file" and "not a run trace".

There is no migration code and no acceptance of older versions, because there are none yet. The
version must be raised on any change to the layout, including an added optional field: models
reject unknown fields, so an older reader could not load the newer file anyway. The same goes for a
new enum value: version 3 (2026-12-19) added `timeout` to the planner failure kinds.

The loader validates fields, it does not re-apply the state reducers' checks (for example that a
result is filed under its own task id). The file is a record of a run, not an input to resume one.

### 3. Sorted keys, UTF-8, `\n`, nothing about the machine

The file is `json.dumps(model_dump(mode="json"), indent=2, sort_keys=True, ensure_ascii=False)`
plus a final newline, written as UTF-8 with `\n` line endings on every platform. Sorting makes the
key order independent of the order in which parallel workers' writes were merged into the
`results`, `verdicts` and `task_status` dictionaries, so two files can be compared line by line.
The cost is that those three dictionaries are alphabetical by task id rather than in plan order;
`plan.tasks` is a list and keeps plan order.

The file is not identical between two runs of the same plan: timestamps and `elapsed_ms` are real
measurements and are exported as recorded. Stripping them would make the demo's file reproducible
but would remove the only timing information a run has.

`write_run_trace` takes the state and a path and adds nothing else: no output path, working
directory, host name, user, settings or environment variables. Settings are left out on purpose;
they include the provider's base URL and API key field, and a trace is the kind of file that gets
shared. Failure messages are exported verbatim, so whatever an exception's text contains is in the
file.

The trace events are written in the order the state holds them. Events of workers in the same
step have no meaningful order between them (ADR 0001); the export does not reorder them, the
demo's `ordered_trace` remains a presentation concern.

### 4. `--trace-out` on the demo, not a setting

`python -m orchestrator.demo --trace-out PATH` writes the file after printing the timeline;
without the flag the demo behaves and prints exactly as before. `main(argv)` takes the arguments
so tests call it directly. An `ORCH_TRACE_PATH` setting that makes every run write a file was
rejected for now: the library has no "run" entry point of its own that could honour it (callers
invoke the compiled graph), so the setting would do nothing outside the demo. Callers use
`write_run_trace(final_state, path)`.

### 5. The diagram is LangGraph's own output, committed, and checked by a test

`render_mermaid(graph)` returns `graph.get_graph().draw_mermaid()` with normalized line endings.
`docs/graph.md` holds that text in one `mermaid` block, followed by hand-written explanations of
the nodes and edges. `python -m orchestrator.tracing.graph_doc` replaces the block and leaves the
rest of the file alone; `tests/test_graph_doc.py` compares the block with the compiled graph and
fails with the command to run. Both sides are compared with `\n` line endings, so a checkout with
CRLF passes.

Considered and rejected:

- A hand-drawn diagram: nicer labels (the fan-out could be drawn as several workers), but
  nothing ties it to the code.
- A test that rewrites the file when it differs: a test run that modifies the working tree hides
  the change it should report, and passes on a machine where the doc was never committed.
- Rendering an image (`draw_mermaid_png`): needs a network call to a rendering service or an extra
  dependency, and a binary file cannot be compared in review. Mermaid text renders on the
  repository host as is.
- Generating the explanations too: they describe behaviour (when each conditional edge is taken)
  that the graph object does not contain.

The diagram is built from default settings and a model that is never called. The compiled nodes
and edges do not depend on settings (the `reassign` edge exists even with
`ORCH_MAX_REASSIGNMENTS=0`, it is just never taken), and a test asserts that.

## Consequences

- New package `orchestrator.tracing` (`export.py`, `graph_doc.py`); no new dependency.
- Any change to the nodes or edges in `build_graph` fails `tests/test_graph_doc.py` until
  `docs/graph.md` is regenerated. An upgrade of LangGraph that changes how it draws Mermaid fails
  the same test and needs the same one-command fix.
- The diagram shows the `Send` fan-out as a single dotted edge to one `worker` node, and the
  colours and layout are LangGraph's defaults. The text under the diagram explains the fan-out.
- A run that ends with an exception (for example `GraphRecursionError`) returns no final state,
  so there is nothing to export; writing a partial trace would need the graph to be streamed or
  checkpointed.
- The file grows with the run (836 lines for the five-task demo); it is written in one piece at
  the end, not appended to while the run is in progress.

## Addendum (2026-12-29): `show` prints a saved trace

Reading a trace took Python code or a look at a thousand lines of JSON. `python -m orchestrator show RUN.json`
prints it with the function that printed the run, `render_timeline`. That function reads a graph state, and
the trace mirrors the state, so `restore_state` is the inverse of `build_run_trace` and nothing is rendered
twice in two ways. Tests require the output to equal what the run printed, for both demo scenarios, an
interrupted run and one that reached its step limit.

- The exit code is 0 for any run that could be shown, also a `partial` or `failed` one: it reports on the
  file, not on the run. A file that cannot be read gives 2 and one line.
- Event details are an open mapping in the schema, so an edited file can load and still lack what the
  timeline needs. That is also refused with one line.
- The restored state is for reading. A run cannot be continued from it, because the state does not say which
  node comes next.
