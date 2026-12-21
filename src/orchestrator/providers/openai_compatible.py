"""Provider for any OpenAI-compatible ``/chat/completions`` endpoint (Ollama, OpenAI, vLLM, ...).

One :meth:`OpenAICompatibleModel.generate` call is one logical model call:

- The JSON schema of the requested Pydantic model goes into the system prompt, and the request
  carries a ``response_format`` (``json_schema``, ``json_object`` or none, from settings), so a
  server that ignores ``response_format`` still sees the contract.
- The reply's message content (one leading, closed ``<think>...</think>`` block and one
  surrounding Markdown code fence are removed) is validated into the schema. Bad JSON, a schema
  mismatch, or a reply without choices or content raises :class:`InvalidModelOutputError`, which
  the calling node turns into a re-ask or a retry. The provider never re-asks by itself.
- HTTP 429, 5xx and transport errors (connection failures, request timeouts) are retried with
  exponential backoff, ``max_retries`` times; then :class:`ProviderUnavailableError`. Any other
  4xx raises :class:`ProviderRequestError` at once.
- Cancellation is never caught: a worker, judge or synthesizer timeout cancels the request or the
  backoff sleep immediately.
- All calls of one model share one ``httpx.AsyncClient`` (one connection pool), created on the
  first call. :meth:`OpenAICompatibleModel.aclose` closes it; the event loop that made the calls
  must still be running. A later call opens a new client, so a closed model stays usable.

The API key is held as a ``SecretStr``, sent only as an ``Authorization`` header when set, and
never logged or put in an error message.
"""

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Final, Self

import httpx
from pydantic import BaseModel, SecretStr, ValidationError

from orchestrator.config import OrchestratorSettings, ResponseFormatMode
from orchestrator.providers.base import (
    InvalidModelOutputError,
    Message,
    ProviderRequestError,
    ProviderUnavailableError,
    Role,
)

type Sleep = Callable[[float], Awaitable[None]]
"""Awaitable delay used between retries; injectable so tests do not wait."""

logger = logging.getLogger(__name__)

MAX_RETRY_AFTER_SECONDS: Final = 60.0
"""Upper bound on a server-requested ``Retry-After`` delay."""

CHECK_TIMEOUT_SECONDS: Final = 10.0
"""Upper bound on :meth:`OpenAICompatibleModel.list_models`, which should answer at once."""

_DETAIL_LIMIT: Final = 300
_FENCE = re.compile(r"\A\s*```[A-Za-z0-9_-]*[ \t]*\r?\n(?P<body>.*?)\r?\n?\s*```\s*\Z", re.DOTALL)
_THINK = re.compile(r"\A\s*<think>.*?</think>", re.DOTALL)

SCHEMA_INSTRUCTIONS = """\
Respond with one JSON object that validates against the JSON schema below. Output only that \
object: no prose before or after it and no Markdown code fences.

JSON schema of {name}:
{schema}"""


class OpenAICompatibleModel:
    """:class:`~orchestrator.providers.base.StructuredModel` over an OpenAI-compatible HTTP API.

    ``transport`` replaces the network (``httpx.MockTransport`` in tests); ``sleep`` replaces
    ``asyncio.sleep`` between retries. Close the model with :meth:`aclose` (or ``async with``)
    before its event loop ends.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: SecretStr | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        retry_base_delay_seconds: float = 1.0,
        response_format: ResponseFormatMode = "json_schema",
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        if not model:
            raise ValueError("model must not be empty")
        if timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}")
        if max_retries < 0:
            raise ValueError(f"max_retries must not be negative, got {max_retries}")
        if retry_base_delay_seconds < 0:
            raise ValueError(
                f"retry_base_delay_seconds must not be negative, got {retry_base_delay_seconds}"
            )
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._models_url = f"{base_url.rstrip('/')}/models"
        self._model = model
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._retry_base_delay_seconds = retry_base_delay_seconds
        self._response_format: ResponseFormatMode = response_format
        self._transport = transport
        self._sleep = sleep
        self._client: httpx.AsyncClient | None = None

    @classmethod
    def from_settings(
        cls,
        settings: OrchestratorSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Sleep = asyncio.sleep,
    ) -> Self:
        if settings.model_name is None:
            raise ValueError("model_name (ORCH_MODEL_NAME) is required for openai_compatible")
        return cls(
            base_url=settings.model_base_url,
            model=settings.model_name,
            api_key=settings.model_api_key,
            timeout_seconds=settings.model_request_timeout_seconds,
            max_retries=settings.model_max_retries,
            retry_base_delay_seconds=settings.model_retry_base_delay_seconds,
            response_format=settings.model_response_format,
            transport=transport,
            sleep=sleep,
        )

    @property
    def name(self) -> str:
        return self._model

    @property
    def url(self) -> str:
        return self._url

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the shared HTTP client and its connections; safe to call more than once."""
        client, self._client = self._client, None
        if client is not None:
            await client.aclose()

    def _http(self) -> httpx.AsyncClient:
        """The shared client, created on first use. Per-request timeouts are passed per call."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                transport=self._transport, timeout=self._timeout_seconds
            )
        return self._client

    def __repr__(self) -> str:
        key = "set" if self._api_key is not None else "none"
        return f"OpenAICompatibleModel(model={self._model!r}, url={self._url!r}, api_key={key})"

    async def generate[T: BaseModel](self, messages: Sequence[Message], schema: type[T]) -> T:
        body = self.request_body(messages, schema)
        payload = await self._post(body)
        content, finish_reason = _reply_content(payload, schema.__name__)
        text = strip_code_fence(strip_reasoning(content))
        try:
            return schema.model_validate_json(text)
        except ValidationError as error:
            invalid = InvalidModelOutputError.from_validation_error(schema.__name__, text, error)
            if finish_reason == "length":
                raise InvalidModelOutputError(
                    schema.__name__,
                    text,
                    ["response was cut off (finish_reason=length)", *invalid.errors],
                ) from error
            raise invalid from error

    def request_body(self, messages: Sequence[Message], schema: type[BaseModel]) -> dict[str, Any]:
        """The JSON body sent to ``/chat/completions`` for one call."""
        json_schema = schema.model_json_schema()
        body: dict[str, Any] = {
            "model": self._model,
            "messages": _with_schema_instructions(messages, schema.__name__, json_schema),
            "stream": False,
        }
        if self._response_format == "json_schema":
            body["response_format"] = {
                "type": "json_schema",
                # strict mode would need every field required; the schemas have defaults.
                "json_schema": {"name": schema.__name__, "schema": json_schema, "strict": False},
            }
        elif self._response_format == "json_object":
            body["response_format"] = {"type": "json_object"}
        return body

    async def list_models(self) -> tuple[str, ...] | None:
        """Ask the server for its models, once and without retries, to check that it is usable.

        Returns ``None`` when the server answers but has no usable ``/models`` list, which is
        not required for chat completions.

        Raises:
            ProviderUnavailableError: no connection, a timeout, HTTP 429 or a 5xx.
            ProviderRequestError: the server refused the credentials (HTTP 401 or 403).
        """
        timeout = min(self._timeout_seconds, CHECK_TIMEOUT_SECONDS)
        try:
            response = await self._http().get(
                self._models_url, headers=self._headers(), timeout=timeout
            )
        except httpx.TransportError as error:
            raise ProviderUnavailableError(1, f"{type(error).__name__}: {error}") from error
        status_code = response.status_code
        if status_code in (401, 403):
            raise ProviderRequestError(status_code, self._detail(response))
        if status_code == 429 or status_code >= 500:
            raise ProviderUnavailableError(1, f"HTTP {status_code}", status_code)
        return _model_ids(_decode_json(response)) if response.is_success else None

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self._api_key is not None:
            headers["Authorization"] = f"Bearer {self._api_key.get_secret_value()}"
        return headers

    async def _post(self, body: dict[str, Any]) -> object:
        headers = self._headers()
        attempts = self._max_retries + 1
        client = self._http()
        for attempt in range(1, attempts + 1):
            status_code: int | None = None
            retry_after: float | None = None
            try:
                response = await client.post(self._url, json=body, headers=headers)
            except httpx.TransportError as error:
                cause = f"{type(error).__name__}: {error}"
            else:
                if response.is_success:
                    return _decode_json(response)
                status_code = response.status_code
                if status_code != 429 and status_code < 500:
                    raise ProviderRequestError(status_code, self._detail(response))
                cause = f"HTTP {status_code}"
                retry_after = _retry_after_seconds(response)

            if attempt == attempts:
                raise ProviderUnavailableError(attempts, cause, status_code)
            delay = self._retry_base_delay_seconds * 2 ** (attempt - 1)
            if retry_after is not None:
                delay = max(delay, retry_after)
            logger.warning(
                "model %s request failed (%s); retry %d/%d in %.2fs",
                self._model,
                cause,
                attempt,
                self._max_retries,
                delay,
            )
            await self._sleep(delay)
        raise AssertionError("unreachable: the retry loop returns or raises")

    def _detail(self, response: httpx.Response) -> str:
        text = response.text.strip() or response.reason_phrase
        if self._api_key is not None:
            secret = self._api_key.get_secret_value()
            if secret:
                text = text.replace(secret, "**********")
        if len(text) > _DETAIL_LIMIT:
            text = text[:_DETAIL_LIMIT] + "..."
        return text


def strip_reasoning(text: str) -> str:
    """Remove one closed ``<think>...</think>`` block at the very start of a reply, if present.

    Local reasoning models often send their reasoning first. An unclosed block is left in place,
    so the reply stays invalid output and is retried; ``<think>`` anywhere else is untouched.
    """
    return _THINK.sub("", text, count=1)


def strip_code_fence(text: str) -> str:
    """Remove one Markdown code fence (```json ... ```) around the whole reply, if present."""
    match = _FENCE.match(text)
    return match.group("body").strip() if match else text.strip()


def _with_schema_instructions(
    messages: Sequence[Message], schema_name: str, json_schema: dict[str, Any]
) -> list[dict[str, str]]:
    """Wire-format messages with the schema instructions merged into the leading system message
    (many chat templates handle only one system message, at the start)."""
    instructions = SCHEMA_INSTRUCTIONS.format(
        name=schema_name, schema=json.dumps(json_schema, separators=(",", ":"))
    )
    wire = [{"role": message.role.value, "content": message.content} for message in messages]
    if wire and wire[0]["role"] == Role.SYSTEM.value:
        wire[0] = {"role": Role.SYSTEM.value, "content": f"{wire[0]['content']}\n\n{instructions}"}
    else:
        wire.insert(0, {"role": Role.SYSTEM.value, "content": instructions})
    return wire


def _decode_json(response: httpx.Response) -> object:
    try:
        return response.json()
    except ValueError:
        return response.text


def _model_ids(payload: object) -> tuple[str, ...] | None:
    """The ids in an OpenAI-style ``{"data": [{"id": ...}]}`` list; ``None`` for other shapes."""
    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return None
    ids = [entry.get("id") for entry in entries if isinstance(entry, dict)]
    return tuple(model_id for model_id in ids if isinstance(model_id, str))


def _reply_content(payload: object, schema_name: str) -> tuple[str, str | None]:
    """The first choice's message content and finish reason, or InvalidModelOutputError."""
    raw = payload if isinstance(payload, str) else json.dumps(payload)
    if not isinstance(payload, dict):
        raise InvalidModelOutputError(schema_name, raw, ["response body is not a JSON object"])
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise InvalidModelOutputError(schema_name, raw, ["response has no choices"])
    choice = choices[0]
    message = choice.get("message") if isinstance(choice, dict) else None
    if not isinstance(message, dict):
        raise InvalidModelOutputError(schema_name, raw, ["first choice has no message"])
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        refusal = message.get("refusal")
        reason = f"model refused: {refusal}" if isinstance(refusal, str) else "message is empty"
        raise InvalidModelOutputError(schema_name, raw, [reason])
    finish_reason = choice.get("finish_reason")
    return content, finish_reason if isinstance(finish_reason, str) else None


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """A numeric ``Retry-After`` header, capped; HTTP-date values are ignored."""
    value = response.headers.get("Retry-After")
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    if seconds != seconds or seconds < 0:  # NaN or negative
        return None
    return min(seconds, MAX_RETRY_AFTER_SECONDS)
