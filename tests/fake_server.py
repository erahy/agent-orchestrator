"""A scripted stand-in for an OpenAI-compatible server. It is not a language model."""

import json
from collections.abc import Callable
from typing import Any

import httpx

from orchestrator.providers import Message
from orchestrator.workers import task_script_key

PLAN: dict[str, Any] = {
    "objective": "Write a short brief",
    "tasks": [
        {"id": "facts", "title": "Facts", "instructions": "Collect facts."},
        {"id": "risks", "title": "Risks", "instructions": "List risks."},
        {
            "id": "brief",
            "title": "Brief",
            "instructions": "Write the brief.",
            "depends_on": ["facts", "risks"],
        },
    ],
}


def completion(content: str | None, *, finish_reason: str = "stop") -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
    }


def reply(content: str | None, **kwargs: str) -> httpx.Response:
    return httpx.Response(200, json=completion(content, **kwargs))


class FakeServer:
    """Mock /chat/completions endpoint for a whole run, answering by requested schema.

    It reads the schema name from ``response_format`` and the task id from the first user
    message, the same way a test reader would; it is not a language model.
    """

    def __init__(self) -> None:
        self.schemas: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "test-model"}]})
        body = json.loads(request.content)
        schema = body["response_format"]["json_schema"]["name"]
        self.schemas.append(schema)
        messages = [Message.model_validate(message) for message in body["messages"]]
        content: dict[str, Any]
        if schema == "Plan":
            content = PLAN
        elif schema == "WorkerOutput":
            task_id = task_script_key(messages, schema)
            content = {"summary": f"{task_id} done", "data": {"task": task_id}}
        elif schema == "JudgeOutput":
            content = {"decision": "accept"}
        else:
            content = {
                "summary": "brief written from facts and risks",
                "contributions": [{"task_id": "brief", "used_for": "the final text"}],
            }
        return reply(f"```json\n{json.dumps(content)}\n```")


class ClosingTransport(httpx.MockTransport):
    """MockTransport that counts how often a client closed it (one per closed client)."""

    def __init__(self, handler: Callable[[httpx.Request], Any]) -> None:
        super().__init__(handler)
        self.closes = 0

    async def aclose(self) -> None:
        self.closes += 1
