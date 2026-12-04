"""Deterministic provider for tests and demo mode. It is not a language model.

:class:`ScriptedModel` ignores what the messages mean and replays fixed responses through the
same validation path a real provider uses, so a script can produce valid output, malformed JSON,
schema-invalid output, an exception or a slow response on demand.

It has two modes:

- **Single script** (``ScriptedModel(responses)``): one list, replayed in call order. Fine for a
  caller that makes its calls one after another, such as the planner.
- **Keyed scripts** (``ScriptedModel.keyed(scripts, key=...)``): one list per key. ``key`` derives
  the script key from the request itself (for workers, the task id in the prompt), and each key
  has its own cursor. Concurrent callers then each replay their own script whatever order the
  event loop schedules them in.
"""

import asyncio
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Self

from pydantic import BaseModel, JsonValue, ValidationError

from orchestrator.providers.base import InvalidModelOutputError, Message


@dataclass(frozen=True, slots=True)
class Delayed:
    """Wait ``seconds`` before producing ``response``; used to script slow calls and timeouts."""

    seconds: float
    response: "ScriptedResponse"

    def __post_init__(self) -> None:
        if self.seconds < 0:
            raise ValueError(f"delay must not be negative, got {self.seconds}")


type ScriptedResponse = str | Mapping[str, JsonValue] | Exception | Delayed
"""A raw JSON string, an already-decoded JSON object, an exception to raise, or a delayed one."""

type ScriptKey = Callable[[Sequence[Message], str], str]
"""Maps a request (messages, schema name) to the key of the script that answers it.

It must depend only on the request, never on timing or call order, so replay stays
deterministic under concurrency.
"""

_SINGLE_SCRIPT = ""


class ScriptExhaustedError(RuntimeError):
    """The scripted model was called more times than a script has responses, or with a key
    that has no script."""


@dataclass(frozen=True, slots=True)
class ScriptedCall:
    messages: tuple[Message, ...]
    schema_name: str
    key: str | None = None
    """Script key the call was answered from; ``None`` in single-script mode."""


class ScriptedModel:
    def __init__(self, responses: Iterable[ScriptedResponse], *, name: str = "scripted") -> None:
        self._scripts: dict[str, list[ScriptedResponse]] = {_SINGLE_SCRIPT: list(responses)}
        self._key: ScriptKey | None = None
        self._cursors: dict[str, int] = {}
        self._name = name
        self.calls: list[ScriptedCall] = []
        """Every call in arrival order. Under concurrency only the per-key order is stable."""

    @classmethod
    def keyed(
        cls,
        scripts: Mapping[str, Iterable[ScriptedResponse]],
        *,
        key: ScriptKey,
        name: str = "scripted",
    ) -> Self:
        model = cls((), name=name)
        model._scripts = {script_key: list(script) for script_key, script in scripts.items()}
        model._key = key
        return model

    @property
    def name(self) -> str:
        return self._name

    @property
    def remaining(self) -> int:
        """Unused responses across all scripts."""
        return sum(self.remaining_for(script_key) for script_key in self._scripts)

    def remaining_for(self, key: str) -> int:
        return max(0, len(self._scripts.get(key, ())) - self._cursors.get(key, 0))

    def calls_for(self, key: str) -> list[ScriptedCall]:
        return [call for call in self.calls if call.key == key]

    async def generate[T: BaseModel](self, messages: Sequence[Message], schema: type[T]) -> T:
        script_key = _SINGLE_SCRIPT if self._key is None else self._key(messages, schema.__name__)
        index = self._cursors.get(script_key, 0)
        self._cursors[script_key] = index + 1
        self.calls.append(
            ScriptedCall(
                tuple(messages), schema.__name__, None if self._key is None else script_key
            )
        )

        script = self._scripts.get(script_key)
        if script is None:
            raise ScriptExhaustedError(
                f"scripted model '{self._name}' has no script for key '{script_key}'"
            )
        if index >= len(script):
            label = "" if self._key is None else f" for key '{script_key}'"
            raise ScriptExhaustedError(
                f"scripted model '{self._name}' has {len(script)} response(s){label} "
                f"and was called {index + 1} times"
            )

        response = script[index]
        while isinstance(response, Delayed):
            await asyncio.sleep(response.seconds)
            response = response.response
        if isinstance(response, Exception):
            raise response
        try:
            if isinstance(response, str):
                return schema.model_validate_json(response)
            return schema.model_validate(response)
        except ValidationError as error:
            raw = response if isinstance(response, str) else json.dumps(response)
            raise InvalidModelOutputError.from_validation_error(
                schema.__name__, raw, error
            ) from error
