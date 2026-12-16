"""Log output with the run, node, task and attempt each line belongs to.

Parallel workers share one process and one event loop, so "request failed; retrying" from the
provider says nothing unless the line also names the task. The nodes put that in a context
variable (:func:`log_context`); asyncio gives every task its own copy, so concurrent workers do
not see each other's. The formatters read it, which is why code that knows nothing about tasks,
such as the model provider, is tagged too.
"""

import json
import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Literal, TextIO

type LogFormat = Literal["text", "json"]

_context: ContextVar[Mapping[str, str | int]] = ContextVar("orchestrator_log_context")


@contextmanager
def log_context(**fields: str | int) -> Iterator[None]:
    """Add ``fields`` to every log line written inside the block, on top of the outer ones."""
    token = _context.set({**_context.get({}), **fields})
    try:
        yield
    finally:
        _context.reset(token)


class JsonFormatter(logging.Formatter):
    """One JSON object per record. The standard keys win over same-named context fields."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, object] = {
            **_context.get({}),
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry)


class TextFormatter(logging.Formatter):
    """``LEVEL logger: message [node=... task_id=... attempt=...]``.

    The run id is left out: a terminal shows one run, and the id would be on every line.
    """

    def __init__(self) -> None:
        super().__init__("%(levelname)s %(name)s: %(message)s")

    def formatMessage(self, record: logging.LogRecord) -> str:  # noqa: N802
        fields = [f"{key}={value}" for key, value in _context.get({}).items() if key != "run_id"]
        suffix = f" [{' '.join(fields)}]" if fields else ""
        return super().formatMessage(record) + suffix


@contextmanager
def logging_to(stream: TextIO, *, log_format: LogFormat, level: int) -> Iterator[None]:
    """Write log records to ``stream`` inside the block, then restore the previous setup.

    ``level`` applies to this package; other libraries keep the root logger's level.
    """
    formatters: dict[str, type[logging.Formatter]] = {"text": TextFormatter, "json": JsonFormatter}
    if log_format not in formatters:
        raise ValueError(f"unknown log format {log_format!r}")
    handler = logging.StreamHandler(stream)
    handler.setFormatter(formatters[log_format]())
    root, package = logging.getLogger(), logging.getLogger("orchestrator")
    previous_level = package.level
    root.addHandler(handler)
    package.setLevel(level)
    try:
        yield
    finally:
        package.setLevel(previous_level)
        root.removeHandler(handler)
