"""Deterministic provider for tests and demo mode. It is not a language model.

:class:`ScriptedModel` ignores the content of the messages it receives and replays a fixed list
of responses, one per call, in order. Each response goes through the same validation path a real
provider uses, so a script can produce valid output, malformed JSON, schema-invalid output or an
exception on demand.
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, JsonValue, ValidationError

from orchestrator.providers.base import InvalidModelOutputError, Message

type ScriptedResponse = str | Mapping[str, JsonValue] | Exception
"""A raw JSON string, an already-decoded JSON object, or an exception to raise."""


class ScriptExhaustedError(RuntimeError):
    """The scripted model was called more times than it has responses."""


@dataclass(frozen=True, slots=True)
class ScriptedCall:
    messages: tuple[Message, ...]
    schema_name: str


class ScriptedModel:
    def __init__(self, responses: Iterable[ScriptedResponse], *, name: str = "scripted") -> None:
        self._responses = list(responses)
        self._name = name
        self.calls: list[ScriptedCall] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def remaining(self) -> int:
        return max(0, len(self._responses) - len(self.calls))

    async def generate[T: BaseModel](self, messages: Sequence[Message], schema: type[T]) -> T:
        index = len(self.calls)
        self.calls.append(ScriptedCall(tuple(messages), schema.__name__))
        if index >= len(self._responses):
            raise ScriptExhaustedError(
                f"scripted model '{self._name}' has {len(self._responses)} response(s) "
                f"and was called {index + 1} times"
            )
        response = self._responses[index]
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
