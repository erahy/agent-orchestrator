"""Vendor-neutral contract between agents and language-model providers.

Agents depend only on :class:`StructuredModel`. A provider turns messages plus a Pydantic schema
into a validated instance of that schema, or raises :class:`InvalidModelOutputError` when the
model's response does not validate. Other provider errors (network, auth, rate limits) propagate
as ordinary exceptions for the calling node to record.
"""

from collections.abc import Sequence
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, ConfigDict, ValidationError


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class Message(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Role
    content: str


class InvalidModelOutputError(Exception):
    """The model responded, but the response is not a valid instance of the requested schema."""

    def __init__(self, schema_name: str, raw_output: str, errors: Sequence[str]) -> None:
        self.schema_name = schema_name
        self.raw_output = raw_output
        self.errors = tuple(errors)
        super().__init__(f"model output is not a valid {schema_name}: {'; '.join(self.errors)}")

    @classmethod
    def from_validation_error(
        cls, schema_name: str, raw_output: str, error: ValidationError
    ) -> "InvalidModelOutputError":
        messages = [
            f"{'.'.join(str(part) for part in detail['loc']) or '<root>'}: {detail['msg']}"
            for detail in error.errors(include_url=False)
        ]
        return cls(schema_name, raw_output, messages)


class StructuredModel(Protocol):
    @property
    def name(self) -> str: ...

    async def generate[T: BaseModel](self, messages: Sequence[Message], schema: type[T]) -> T:
        """Return a validated ``schema`` instance for ``messages``.

        Raises:
            InvalidModelOutputError: the response did not validate against ``schema``.
        """
        ...
