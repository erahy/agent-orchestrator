# Changelog

## 1.0.0 (not released yet)

The first release. No tag exists, and the package version is still 0.1.0.

### What works

Checked by the test suite on Windows and in CI on Ubuntu (Python 3.12 and 3.14), with scripted models.

- **Planning**: an objective becomes a plan of dependent tasks. Duplicate ids, unknown dependencies, cycles and
  unregistered tools are refused, and the planner is asked again with the reasons.
- **Parallel workers**: independent tasks run at the same time. Each worker gets its task, the results it depends
  on and the tools it may use, and has a timeout per attempt.
- **Judging**: every result is accepted, sent back with reasons, or retried. Dependants start only on accepted
  results. A review that fails leaves the result marked as unreviewed.
- **Recovery**: failed and rejected attempts share one bounded retry budget. When it is spent, the planner can
  write a replacement task, again within a budget.
- **Synthesis**: the final report uses accepted results only and always lists what was abandoned, blocked or
  unreviewed.
- **Tools**: an arithmetic calculator and a date calculator, offline and without side effects.
- **Failure demo**: one scenario that recovers and one that cannot, with the same output on every run.
- **Traces and logs**: a versioned `run.json`, `show` to read it back, and text or JSON logs that carry the run,
  node, task and attempt.
- **Interrupted runs**: Ctrl+C, SIGTERM (Linux and macOS) and the step limit keep the work done so far.
- **Docker image** for the demo and the `run` command, built and run in CI.
- **Pinned versions**: `constraints.txt` holds the versions the checks last passed with, and CI and the image install
  them.

### Unverified

- No live model has run. The prompts, the JSON modes and the default timeouts are untested on one; the
  timeouts (30 and 60 seconds) are probably too short for a local model on a CPU.
- The OpenAI-compatible provider has only talked to mocked and scripted servers.

### Known limits

- No tool with side effects: a retried attempt would repeat them.
- The synthesizer reports conflicts between results but does not resolve them.
- An interrupted run loses the results of the step in progress, and a run cannot be resumed from its trace.
- A trace file is readable only by the version of the format that wrote it.
- On Windows, outside a container, SIGTERM ends the process without a trace.

The full list is in [PROJECT_STATUS.md](PROJECT_STATUS.md).
