"""Vendor-neutral contract between agents and language-model providers.

Agents depend only on :class:`StructuredModel`. A provider turns messages plus a Pydantic schema
into a validated instance of that schema, or raises :class:`InvalidModelOutputError` when the
model's response does not validate. Transport and API failures raise a :class:`ProviderError`
subclass (or, for test doubles, any exception); the calling node records them like any other
exception. Only :class:`InvalidModelOutputError` triggers a re-ask.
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


class ProviderError(Exception):
    """The provider could not produce a response (as opposed to producing an invalid one)."""


class ProviderRequestError(ProviderError):
    """The endpoint rejected the request (an HTTP 4xx other than 429). Retrying cannot help."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"model request rejected with HTTP {status_code}: {detail}")


class ProviderUnavailableError(ProviderError):
    """Rate limits (429), server errors (5xx) or transport errors persisted through every
    attempt."""

    def __init__(self, attempts: int, cause: str, status_code: int | None = None) -> None:
        self.attempts = attempts
        self.cause = cause
        self.status_code = status_code
        super().__init__(f"model endpoint unavailable after {attempts} attempt(s): {cause}")


class StructuredModel(Protocol):
    @property
    def name(self) -> str: ...

    async def generate[T: BaseModel](self, messages: Sequence[Message], schema: type[T]) -> T:
        """Return a validated ``schema`` instance for ``messages``.

        Raises:
            InvalidModelOutputError: the response did not validate against ``schema``.
        """
        ...
