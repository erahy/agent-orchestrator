# ADR 0005: OpenAI-compatible HTTP provider

- Status: accepted
- Date: 2026-12-10

## Context

Every agent talks to a model through `StructuredModel.generate(messages, schema)` (ADR 0001), and
so far only `ScriptedModel` implemented it. Real runs need a provider for an actual model. The
target for local runs is Ollama, which serves an OpenAI-compatible API at
`http://localhost:11434/v1`; the same API shape is offered by OpenAI and by most self-hosted
servers (vLLM, llama.cpp, LM Studio). The existing nodes already define what a provider must do
on failure: `InvalidModelOutputError` means "the model answered badly" and leads to a planner
re-ask or a counted task retry; any other exception is recorded as a failure of the attempt.

## Decisions

### 1. One provider for the OpenAI `/chat/completions` shape, over plain httpx

`OpenAICompatibleModel` posts to `{ORCH_MODEL_BASE_URL}/chat/completions` with `httpx` instead of
a vendor SDK. The request and response fields used are few and stable, httpx is already in the
dependency tree (it is now declared directly), and `httpx.MockTransport` lets tests drive the
real request and response code without a network. A new `httpx.AsyncClient` is opened per
`generate` call and reused across its retries: no client outlives an event loop and nothing
needs closing, at the cost of no connection reuse between calls, which is negligible next to
model latency.

(Changed on 2026-12-21: all calls of one model now share one `httpx.AsyncClient`, created on the
first call, so a run with parallel workers keeps its connections, and its TLS sessions with a
hosted API, instead of opening one per call. The cost is the one the original choice avoided: the
client must be closed before its event loop ends. `OpenAICompatibleModel.aclose()` (or
`async with model`) does that, is safe to call twice, and leaves the model usable, because the
next call opens a new client. The `run` command closes it on every way out: a complete run, a
failed one, the step limit, Ctrl+C, and a server that fails the check. Code that builds a model
with `build_model` for its own `asyncio.run` should close it the same way. Per-call timeouts are
passed per request, so the server check keeps its 10-second bound on the shared client.)

### 2. The schema goes in the prompt and in `response_format`

The JSON schema of the requested Pydantic model is appended to the first system message (or sent
as a leading system message), because many chat templates handle only one system message. The
request also carries `response_format`, chosen by `ORCH_MODEL_RESPONSE_FORMAT`:

- `json_schema` (default): `{"type": "json_schema", "json_schema": {"name", "schema", "strict":
  false}}`. Strict mode is off because it requires every property to be required, and the domain
  schemas have defaults.
- `json_object`: JSON mode only, for servers that do not accept a schema.
- `none`: no field, for servers that reject `response_format` altogether.

There is no automatic fallback between modes: detecting "this server does not support
json_schema" from error bodies would be guesswork per server, and a wrong guess would hide a
real 400. The setting is explicit and the schema is in the prompt in every mode.

### 3. Validation failures are `InvalidModelOutputError`; the provider never re-asks

The first choice's message content is stripped of one surrounding Markdown code fence and
validated with `schema.model_validate_json`. Invalid JSON, a schema mismatch, a body that is not
a JSON object, no choices, no message, empty content or a refusal all raise
`InvalidModelOutputError` with the raw text, exactly like `ScriptedModel`. A reply cut off by
the token limit (`finish_reason=length`) says so in the first error. Re-asking stays the job of
the planner (with feedback) and the scheduler (counted retries), so one retry budget exists per
concern and every re-ask is in the trace.

### 4. Bounded transport retries inside the provider, typed errors out

HTTP 429, any 5xx and `httpx.TransportError` (connection errors, request timeouts) are retried
up to `ORCH_MODEL_MAX_RETRIES` times with exponential backoff from
`ORCH_MODEL_RETRY_BASE_DELAY_SECONDS`; a numeric `Retry-After` header can lengthen a delay
(capped at 60 s). When the attempts run out, `ProviderUnavailableError` carries the attempt count
and the last cause. Any other 4xx raises `ProviderRequestError` at once (wrong model name, bad
key, malformed request: retrying cannot help). Both subclass `ProviderError` in
`providers/base.py`, so other HTTP providers can reuse them. These retries are transport-level
and invisible to the graph; they are logged as warnings. The sleep function is injectable so
tests do not wait. There is no jitter, which keeps tests deterministic; a single client has no
thundering herd to spread out.

### 5. Cancellation passes through

Nothing in the provider catches `CancelledError` (or `BaseException`). When a worker, judge or
synthesizer deadline (`asyncio.timeout`) expires, the in-flight request or backoff sleep is
cancelled at once and the node records a timeout (ADR 0002). An httpx request timeout raises an
httpx exception, never the builtin `TimeoutError`, so it cannot be confused with a node deadline.

### 6. Settings and secrets

Endpoint settings are `ORCH_*` fields on `OrchestratorSettings`: base URL (absolute http/https,
trailing slash removed), model name (required when `ORCH_MODEL_PROVIDER=openai_compatible`), an
optional `SecretStr` API key, request timeout, retry count, base delay and response-format mode.
The key is sent only as an `Authorization: Bearer` header and only when set (Ollama needs none);
it is not in `repr` of the settings or the model, not in log messages, and is masked if an error
body echoes it. `build_model(settings)` builds the configured provider; it refuses `scripted`,
which needs scripts and is built in code.

## Consequences

- A real run is `build_graph(build_model(settings), settings)`; one model serves every role.
- The provider is covered by tests against `httpx.MockTransport`, including a full graph run and a
  planner re-ask. No live run has been made: neither Ollama with a pulled model nor an API key is
  available on the development machine, so prompt quality and each server's `response_format`
  support are unverified.
- The planner has no deadline of its own; with this provider its worst case is bounded
  by the request timeout times the attempts plus the backoff delays. (Changed on 2026-12-19:
  `ORCH_PLANNER_TIMEOUT_SECONDS` bounds each planner call.)
- Default node timeouts (30 s for workers and the judge) may be short for a local model on CPU;
  the README example raises them.
- Reasoning models that put text before the JSON (for example a `<think>` block) are not handled
  beyond fence stripping; their replies fail validation and are re-asked or retried.
  (Changed on 2026-12-21: one closed `<think>...</think>` block at the very start of a reply is
  removed before the fence and the JSON are read. An unclosed block, or one after other text, is
  still invalid output.)
