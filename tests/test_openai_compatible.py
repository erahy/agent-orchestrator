"""OpenAICompatibleModel against httpx.MockTransport only; nothing here opens a socket."""

import asyncio
import json
import logging
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, SecretStr

from orchestrator.config import OrchestratorSettings, ResponseFormatMode
from orchestrator.graph import build_graph, run_config
from orchestrator.planning.planner import plan_objective
from orchestrator.providers import (
    InvalidModelOutputError,
    Message,
    OpenAICompatibleModel,
    ProviderRequestError,
    ProviderUnavailableError,
    Role,
    StructuredModel,
    build_model,
)
from orchestrator.providers.openai_compatible import strip_code_fence, strip_reasoning
from orchestrator.schema import RunOutcome, TaskStatus
from tests.fake_server import PLAN, ClosingTransport, FakeServer, completion, reply

BASE_URL = "http://llm.test/v1"
API_KEY = "sk-test-not-a-real-key-123"
MESSAGES = [
    Message(role=Role.SYSTEM, content="You answer questions."),
    Message(role=Role.USER, content="What is the answer?"),
]


class Answer(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    value: int
    note: str = ""


type Handler = Callable[[httpx.Request], httpx.Response]


class Recorder:
    """Mock endpoint: answers each request with the next scripted response and records it."""

    def __init__(self, *responses: httpx.Response | Exception) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def body(self, index: int = 0) -> dict[str, Any]:
        body: dict[str, Any] = json.loads(self.requests[index].content)
        return body


class Sleeps:
    """Injected sleep: records the delays instead of waiting."""

    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


def make_model(
    handler: Handler,
    *,
    api_key: str | None = None,
    max_retries: int = 2,
    response_format: ResponseFormatMode = "json_schema",
    sleep: Sleeps | None = None,
) -> OpenAICompatibleModel:
    return OpenAICompatibleModel(
        base_url=BASE_URL,
        model="test-model",
        api_key=None if api_key is None else SecretStr(api_key),
        max_retries=max_retries,
        retry_base_delay_seconds=0.5,
        response_format=response_format,
        transport=httpx.MockTransport(handler),
        sleep=Sleeps() if sleep is None else sleep,
    )


def generate(model: StructuredModel) -> Answer:
    return asyncio.run(model.generate(MESSAGES, Answer))


# --- success and request shape ---------------------------------------------------------------


def test_valid_reply_is_validated_into_the_schema() -> None:
    endpoint = Recorder(reply('{"value": 42}'))
    assert generate(make_model(endpoint)) == Answer(value=42)
    request = endpoint.requests[0]
    assert request.method == "POST"
    assert str(request.url) == f"{BASE_URL}/chat/completions"


def test_request_body_carries_model_messages_and_json_schema_response_format() -> None:
    endpoint = Recorder(reply('{"value": 1}'))
    generate(make_model(endpoint))
    body = endpoint.body()
    assert body["model"] == "test-model"
    assert body["stream"] is False
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "Answer", "schema": Answer.model_json_schema(), "strict": False},
    }
    roles = [message["role"] for message in body["messages"]]
    assert roles == ["system", "user"]
    system = body["messages"][0]["content"]
    assert system.startswith("You answer questions.\n\n")
    assert "JSON schema of Answer:" in system
    assert json.dumps(Answer.model_json_schema(), separators=(",", ":")) in system
    assert body["messages"][1]["content"] == "What is the answer?"


def test_schema_instructions_become_a_leading_system_message_when_there_is_none() -> None:
    endpoint = Recorder(reply('{"value": 1}'))
    model = make_model(endpoint)
    asyncio.run(model.generate([Message(role=Role.USER, content="hi")], Answer))
    messages = endpoint.body()["messages"]
    assert [message["role"] for message in messages] == ["system", "user"]
    assert messages[0]["content"].startswith("Respond with one JSON object")


def test_json_object_response_format() -> None:
    endpoint = Recorder(reply('{"value": 1}'))
    generate(make_model(endpoint, response_format="json_object"))
    body = endpoint.body()
    assert body["response_format"] == {"type": "json_object"}
    assert "JSON schema of Answer:" in body["messages"][0]["content"]


def test_response_format_none_sends_no_field_but_keeps_schema_in_prompt() -> None:
    endpoint = Recorder(reply('{"value": 1}'))
    generate(make_model(endpoint, response_format="none"))
    body = endpoint.body()
    assert "response_format" not in body
    assert "JSON schema of Answer:" in body["messages"][0]["content"]


# --- reply parsing ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "content",
    [
        '```json\n{"value": 7}\n```',
        '```\n{"value": 7}\n```',
        '  ```JSON\r\n{"value": 7}\r\n```  \n',
        '\n{"value": 7}\n',
    ],
)
def test_fenced_or_padded_json_is_accepted(content: str) -> None:
    assert generate(make_model(Recorder(reply(content)))) == Answer(value=7)


def test_strip_code_fence_leaves_unfenced_text_alone() -> None:
    assert strip_code_fence('{"a": "```"}') == '{"a": "```"}'
    assert strip_code_fence("text ```json\n{}\n```") == "text ```json\n{}\n```"


@pytest.mark.parametrize(
    "content",
    [
        '<think>The user wants 7.</think>{"value": 7}',
        '\n<think>\nStep 1: {"value": 1}\n</think>\n\n{"value": 7}\n',
        '<think>plan</think>\n```json\n{"value": 7}\n```',
    ],
)
def test_leading_reasoning_block_is_removed(content: str) -> None:
    assert generate(make_model(Recorder(reply(content)))) == Answer(value=7)


def test_unclosed_reasoning_block_is_invalid_output() -> None:
    with pytest.raises(InvalidModelOutputError) as excinfo:
        generate(make_model(Recorder(reply('<think>still thinking {"value": 7}'))))
    assert excinfo.value.raw_output.startswith("<think>")


def test_strip_reasoning_only_touches_a_leading_block() -> None:
    assert strip_reasoning('{"a": "<think>x</think>"}') == '{"a": "<think>x</think>"}'
    assert strip_reasoning('text <think>x</think>{"a": 1}') == 'text <think>x</think>{"a": 1}'
    assert strip_reasoning("<think>a</think><think>b</think>{}") == "<think>b</think>{}"


def test_invalid_json_raises_invalid_model_output() -> None:
    with pytest.raises(InvalidModelOutputError) as excinfo:
        generate(make_model(Recorder(reply("The answer is 42."))))
    assert excinfo.value.schema_name == "Answer"
    assert excinfo.value.raw_output == "The answer is 42."
    assert any("JSON" in error for error in excinfo.value.errors)


def test_schema_mismatch_raises_invalid_model_output_with_field_errors() -> None:
    with pytest.raises(InvalidModelOutputError) as excinfo:
        generate(make_model(Recorder(reply('{"value": "many", "extra": 1}'))))
    errors = excinfo.value.errors
    assert any(error.startswith("value:") for error in errors)
    assert any(error.startswith("extra:") for error in errors)


def test_truncated_reply_says_it_was_cut_off() -> None:
    endpoint = Recorder(reply('{"value": ', finish_reason="length"))
    with pytest.raises(InvalidModelOutputError) as excinfo:
        generate(make_model(endpoint))
    assert excinfo.value.errors[0] == "response was cut off (finish_reason=length)"


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"choices": []}, "response has no choices"),
        ({"object": "chat.completion"}, "response has no choices"),
        ({"choices": [{"index": 0}]}, "first choice has no message"),
        (completion(None), "message is empty"),
        (completion("   "), "message is empty"),
        (
            {"choices": [{"message": {"content": None, "refusal": "I can't."}}]},
            "model refused: I can't.",
        ),
        ([1, 2], "response body is not a JSON object"),
    ],
)
def test_reply_without_usable_content_raises_invalid_model_output(
    payload: object, expected: str
) -> None:
    endpoint = Recorder(httpx.Response(200, json=payload))
    with pytest.raises(InvalidModelOutputError) as excinfo:
        generate(make_model(endpoint))
    assert excinfo.value.errors == (expected,)


def test_non_json_success_body_raises_invalid_model_output() -> None:
    endpoint = Recorder(httpx.Response(200, text="<html>proxy page</html>"))
    with pytest.raises(InvalidModelOutputError) as excinfo:
        generate(make_model(endpoint))
    assert excinfo.value.raw_output == "<html>proxy page</html>"


def test_invalid_output_is_not_retried_by_the_provider() -> None:
    endpoint = Recorder(reply("nope"), reply('{"value": 1}'))
    with pytest.raises(InvalidModelOutputError):
        generate(make_model(endpoint))
    assert len(endpoint.requests) == 1


# --- retries ---------------------------------------------------------------------------------


def test_429_then_success_retries_after_backoff() -> None:
    sleeps = Sleeps()
    endpoint = Recorder(httpx.Response(429), reply('{"value": 3}'))
    assert generate(make_model(endpoint, sleep=sleeps)) == Answer(value=3)
    assert len(endpoint.requests) == 2
    assert sleeps.delays == [0.5]


def test_retry_after_header_extends_the_delay_and_is_capped() -> None:
    sleeps = Sleeps()
    endpoint = Recorder(
        httpx.Response(429, headers={"Retry-After": "2"}),
        httpx.Response(429, headers={"Retry-After": "3600"}),
        httpx.Response(429, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}),
        reply('{"value": 3}'),
    )
    assert generate(make_model(endpoint, max_retries=3, sleep=sleeps)) == Answer(value=3)
    assert sleeps.delays == [2.0, 60.0, 2.0]


def test_5xx_exhausted_raises_provider_unavailable_after_bounded_attempts() -> None:
    sleeps = Sleeps()
    endpoint = Recorder(httpx.Response(503), httpx.Response(500), httpx.Response(502))
    with pytest.raises(ProviderUnavailableError) as excinfo:
        generate(make_model(endpoint, max_retries=2, sleep=sleeps))
    assert excinfo.value.attempts == 3
    assert excinfo.value.status_code == 502
    assert str(excinfo.value) == "model endpoint unavailable after 3 attempt(s): HTTP 502"
    assert len(endpoint.requests) == 3
    assert sleeps.delays == [0.5, 1.0]


def test_transport_errors_are_retried() -> None:
    sleeps = Sleeps()
    endpoint = Recorder(
        httpx.ConnectError("connection refused"),
        httpx.ReadTimeout("timed out"),
        reply('{"value": 5}'),
    )
    assert generate(make_model(endpoint, sleep=sleeps)) == Answer(value=5)
    assert len(endpoint.requests) == 3
    assert sleeps.delays == [0.5, 1.0]


def test_transport_errors_exhausted_name_the_last_cause() -> None:
    endpoint = Recorder(httpx.ConnectError("connection refused"))
    with pytest.raises(ProviderUnavailableError) as excinfo:
        generate(make_model(endpoint, max_retries=0))
    assert excinfo.value.status_code is None
    assert excinfo.value.cause == "ConnectError: connection refused"


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_4xx_other_than_429_is_not_retried(status: int) -> None:
    sleeps = Sleeps()
    endpoint = Recorder(
        httpx.Response(status, json={"error": {"message": "model 'x' not found"}}),
        reply('{"value": 1}'),
    )
    with pytest.raises(ProviderRequestError) as excinfo:
        generate(make_model(endpoint, sleep=sleeps))
    assert excinfo.value.status_code == status
    assert "model 'x' not found" in excinfo.value.detail
    assert len(endpoint.requests) == 1
    assert sleeps.delays == []


def test_long_error_body_is_truncated() -> None:
    endpoint = Recorder(httpx.Response(400, text="x" * 1000))
    with pytest.raises(ProviderRequestError) as excinfo:
        generate(make_model(endpoint))
    assert len(excinfo.value.detail) == 303


def test_cancellation_interrupts_a_request_in_flight() -> None:
    started = asyncio.Event()

    async def slow(request: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.sleep(30)
        return reply('{"value": 1}')

    model = OpenAICompatibleModel(
        base_url=BASE_URL, model="test-model", transport=httpx.MockTransport(slow)
    )

    async def scenario() -> None:
        async with asyncio.timeout(0.05):
            await model.generate(MESSAGES, Answer)

    with pytest.raises(TimeoutError):
        asyncio.run(scenario())
    assert started.is_set()


def test_cancellation_interrupts_the_backoff_sleep() -> None:
    model = OpenAICompatibleModel(
        base_url=BASE_URL,
        model="test-model",
        retry_base_delay_seconds=30,
        transport=httpx.MockTransport(Recorder(httpx.Response(503), reply('{"value": 1}'))),
    )

    async def scenario() -> None:
        async with asyncio.timeout(0.05):
            await model.generate(MESSAGES, Answer)

    with pytest.raises(TimeoutError):
        asyncio.run(scenario())


# --- one HTTP client per model ----------------------------------------------------------------


def shared_model(transport: ClosingTransport) -> OpenAICompatibleModel:
    return OpenAICompatibleModel(base_url=BASE_URL, model="test-model", transport=transport)


def test_calls_share_one_client_until_aclose() -> None:
    endpoint = Recorder(
        httpx.Response(200, json={"data": [{"id": "test-model"}]}),
        reply('{"value": 1}'),
        reply('{"value": 2}'),
    )
    transport = ClosingTransport(endpoint)
    model = shared_model(transport)

    async def scenario() -> list[int]:
        await model.list_models()
        values = [(await model.generate(MESSAGES, Answer)).value for _ in range(2)]
        assert transport.closes == 0, "no call closes the shared client"
        await model.aclose()
        return values

    assert asyncio.run(scenario()) == [1, 2]
    assert transport.closes == 1
    check, call = endpoint.requests[0], endpoint.requests[1]
    assert check.extensions["timeout"]["read"] == 10.0, "the server check keeps its short timeout"
    assert call.extensions["timeout"]["read"] == 60.0


def test_aclose_is_safe_twice_and_before_any_call() -> None:
    transport = ClosingTransport(Recorder(reply('{"value": 1}')))
    model = shared_model(transport)

    async def scenario() -> None:
        await model.aclose()
        await model.generate(MESSAGES, Answer)
        await model.aclose()
        await model.aclose()

    asyncio.run(scenario())
    assert transport.closes == 1


def test_a_closed_model_opens_a_new_client_on_the_next_call() -> None:
    transport = ClosingTransport(Recorder(reply('{"value": 1}'), reply('{"value": 2}')))
    model = shared_model(transport)

    async def scenario() -> int:
        async with model:
            await model.generate(MESSAGES, Answer)
        assert transport.closes == 1
        async with model:
            return (await model.generate(MESSAGES, Answer)).value

    assert asyncio.run(scenario()) == 2
    assert transport.closes == 2


def test_concurrent_calls_share_the_client() -> None:
    transport = ClosingTransport(lambda _: reply('{"value": 7}'))
    model = shared_model(transport)

    async def scenario() -> list[Answer]:
        async with model:
            return await asyncio.gather(*(model.generate(MESSAGES, Answer) for _ in range(5)))

    assert asyncio.run(scenario()) == [Answer(value=7)] * 5
    assert transport.closes == 1


# --- API key ---------------------------------------------------------------------------------


def test_authorization_header_is_sent_when_a_key_is_set() -> None:
    endpoint = Recorder(reply('{"value": 1}'))
    generate(make_model(endpoint, api_key=API_KEY))
    assert endpoint.requests[0].headers["Authorization"] == f"Bearer {API_KEY}"


def test_no_authorization_header_without_a_key() -> None:
    endpoint = Recorder(reply('{"value": 1}'))
    generate(make_model(endpoint))
    assert "Authorization" not in endpoint.requests[0].headers


def test_key_is_not_in_repr_logs_or_errors(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    endpoint = Recorder(
        httpx.Response(500),
        httpx.Response(401, json={"error": f"invalid key {API_KEY}"}),
    )
    model = make_model(endpoint, api_key=API_KEY)
    with pytest.raises(ProviderRequestError) as excinfo:
        generate(model)
    assert caplog.records, "the retry should have been logged"
    assert API_KEY not in caplog.text
    assert API_KEY not in str(excinfo.value)
    assert "**********" in str(excinfo.value)
    assert API_KEY not in repr(model)
    assert "api_key=set" in repr(model)


def test_key_is_not_in_settings_repr() -> None:
    settings = OrchestratorSettings(
        _env_file=None,
        model_provider="openai_compatible",
        model_name="m",
        model_api_key=SecretStr(API_KEY),
    )
    assert API_KEY not in repr(settings)
    assert API_KEY not in str(settings.model_dump())


# --- settings and factory --------------------------------------------------------------------


def test_build_model_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORCH_MODEL_PROVIDER", "openai_compatible")
    monkeypatch.setenv("ORCH_MODEL_BASE_URL", "http://ollama.test:11434/v1/")
    monkeypatch.setenv("ORCH_MODEL_NAME", "llama3.1:8b")
    monkeypatch.setenv("ORCH_MODEL_API_KEY", API_KEY)
    monkeypatch.setenv("ORCH_MODEL_MAX_RETRIES", "0")
    monkeypatch.setenv("ORCH_MODEL_RESPONSE_FORMAT", "json_object")
    endpoint = Recorder(reply('{"value": 9}'))
    model = build_model(
        OrchestratorSettings(_env_file=None), transport=httpx.MockTransport(endpoint)
    )
    assert isinstance(model, OpenAICompatibleModel)
    assert model.name == "llama3.1:8b"
    assert model.url == "http://ollama.test:11434/v1/chat/completions"
    assert generate(model) == Answer(value=9)
    request = endpoint.requests[0]
    assert str(request.url) == "http://ollama.test:11434/v1/chat/completions"
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert endpoint.body()["model"] == "llama3.1:8b"
    assert endpoint.body()["response_format"] == {"type": "json_object"}


def test_build_model_refuses_the_scripted_provider(settings: OrchestratorSettings) -> None:
    with pytest.raises(ValueError, match="built in code"):
        build_model(settings)


def test_constructor_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="model"):
        OpenAICompatibleModel(base_url=BASE_URL, model="")
    with pytest.raises(ValueError, match="timeout_seconds"):
        OpenAICompatibleModel(base_url=BASE_URL, model="m", timeout_seconds=0)
    with pytest.raises(ValueError, match="max_retries"):
        OpenAICompatibleModel(base_url=BASE_URL, model="m", max_retries=-1)
    with pytest.raises(ValueError, match="retry_base_delay_seconds"):
        OpenAICompatibleModel(base_url=BASE_URL, model="m", retry_base_delay_seconds=-1)


# --- the provider inside the orchestrator ----------------------------------------------------


def provider_settings() -> OrchestratorSettings:
    return OrchestratorSettings(
        _env_file=None,
        model_provider="openai_compatible",
        model_name="test-model",
        model_base_url=BASE_URL,
    )


def test_planner_node_uses_the_provider_and_reasks_after_invalid_output() -> None:
    endpoint = Recorder(reply("Sure! Here is a plan: ..."), reply(json.dumps(PLAN)))
    model = build_model(provider_settings(), transport=httpx.MockTransport(endpoint))
    update = asyncio.run(
        plan_objective(PLAN["objective"], model=model, max_attempts=2, timeout_seconds=5)
    )
    assert update["plan"] is not None
    assert [task.id for task in update["plan"].tasks] == ["facts", "risks", "brief"]
    assert [failure.error_type for failure in update["planner_failures"]] == [
        "InvalidModelOutputError"
    ]
    # The re-ask carries the rejected output back to the model.
    second = endpoint.body(1)["messages"]
    assert second[-2] == {"role": "assistant", "content": "Sure! Here is a plan: ..."}


def test_full_graph_runs_on_the_provider_over_a_mock_transport() -> None:
    server = FakeServer()
    settings = provider_settings()
    graph = build_graph(build_model(settings, transport=httpx.MockTransport(server)), settings)
    final = asyncio.run(
        graph.ainvoke({"objective": PLAN["objective"]}, config=run_config(settings))
    )
    assert final["task_status"] == dict.fromkeys(["facts", "risks", "brief"], TaskStatus.SUCCEEDED)
    report = final["final_report"]
    assert report.outcome is RunOutcome.COMPLETE
    assert report.summary == "brief written from facts and risks"
    assert server.schemas.count("Plan") == 1
    assert server.schemas.count("WorkerOutput") == 3
    assert server.schemas.count("JudgeOutput") == 3
    assert server.schemas[-1] == "SynthesisOutput"


# --- the /models check -----------------------------------------------------------------------


def list_models(handler: Handler, **kwargs: Any) -> tuple[str, ...] | None:
    return asyncio.run(make_model(handler, **kwargs).list_models())


def test_list_models_returns_the_listed_ids_and_sends_the_key() -> None:
    endpoint = Recorder(httpx.Response(200, json={"data": [{"id": "a"}, {"id": "b"}, {"x": 1}]}))
    assert list_models(endpoint, api_key=API_KEY) == ("a", "b")
    request = endpoint.requests[0]
    assert (request.method, str(request.url)) == ("GET", f"{BASE_URL}/models")
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(404),
        httpx.Response(200, text="<html>"),
        httpx.Response(200, json=["a"]),
        httpx.Response(200, json={"data": None}),
    ],
)
def test_list_models_is_none_when_the_server_has_no_usable_list(response: httpx.Response) -> None:
    assert list_models(Recorder(response)) is None


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (httpx.ConnectError("refused"), ProviderUnavailableError),
        (httpx.ReadTimeout("slow"), ProviderUnavailableError),
        (httpx.Response(503), ProviderUnavailableError),
        (httpx.Response(429), ProviderUnavailableError),
        (httpx.Response(401, text=f"bad key {API_KEY}"), ProviderRequestError),
        (httpx.Response(403), ProviderRequestError),
    ],
)
def test_list_models_failures_are_typed_and_not_retried(
    response: httpx.Response | Exception, error: type[Exception]
) -> None:
    endpoint = Recorder(response)
    with pytest.raises(error) as raised:
        list_models(endpoint, api_key=API_KEY)
    assert len(endpoint.requests) == 1
    assert API_KEY not in str(raised.value)
