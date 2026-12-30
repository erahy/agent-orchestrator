"""A scripted stand-in for an OpenAI-compatible server. It is not a language model."""

import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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


class ReassigningServer(FakeServer):
    """A run in which task ``facts`` fails twice and the planner replaces it with ``archive``.

    ``facts`` gets an HTTP 500, then a reply that is not JSON. The first replacement reuses the id
    ``facts``; only a request that carries the rejection gets the usable one. The judge sends the
    first ``archive`` result back once. The report uses ``brief`` only when that task has run.
    """

    def __init__(self) -> None:
        super().__init__()
        self.requests: list[tuple[str, str, list[Message]]] = []
        """Schema, task id (empty when the request is not about one task) and messages."""

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return super().__call__(request)
        body = json.loads(request.content)
        schema = body["response_format"]["json_schema"]["name"]
        messages = [Message.model_validate(message) for message in body["messages"]]
        about_a_task = schema in ("WorkerOutput", "JudgeOutput")
        task_id = task_script_key(messages, schema) if about_a_task else ""
        earlier = sum((schema, task_id) == seen[:2] for seen in self.requests)
        self.requests.append((schema, task_id, messages))

        if (schema, task_id) == ("WorkerOutput", "facts"):
            return httpx.Response(500) if earlier == 0 else reply("Here are the facts:")
        if schema == "Task":
            rejected = "already used in the plan" in messages[-1].content
            replacement = {
                "id": "archive" if rejected else "facts",
                "title": "Archive",
                "instructions": "Collect the facts from the archive.",
            }
            return reply(json.dumps(replacement))
        if (schema, task_id, earlier) == ("JudgeOutput", "archive", 0):
            return reply(json.dumps({"decision": "revise", "reasons": ["name the source"]}))
        if schema == "SynthesisOutput" and "brief done" not in messages[-1].content:
            return reply(json.dumps({"summary": "only the risks are known"}))
        return super().__call__(request)


@contextmanager
def serve(handler: Callable[[httpx.Request], httpx.Response | None]) -> Iterator[str]:
    """``handler`` behind a real socket on 127.0.0.1; yields its base URL.

    When the handler returns ``None`` the connection is closed without an answer.
    """

    class RequestHandler(BaseHTTPRequestHandler):
        def _answer(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            response = handler(
                httpx.Request(self.command, f"http://llm.test{self.path}", content=body)
            )
            if response is None:
                return
            self.send_response(response.status_code)
            self.send_header("Content-Length", str(len(response.content)))
            self.end_headers()
            self.wfile.write(response.content)

        do_GET = do_POST = _answer  # noqa: N815

        def log_message(self, format: str, *args: object) -> None:
            """Keep the test output clean."""

    server = ThreadingHTTPServer(("127.0.0.1", 0), RequestHandler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


class ClosingTransport(httpx.MockTransport):
    """MockTransport that counts how often a client closed it (one per closed client)."""

    def __init__(self, handler: Callable[[httpx.Request], Any]) -> None:
        super().__init__(handler)
        self.closes = 0

    async def aclose(self) -> None:
        self.closes += 1
