import asyncio

import pytest
from pydantic import BaseModel

from orchestrator.providers import (
    InvalidModelOutputError,
    Message,
    Role,
    ScriptedModel,
    ScriptExhaustedError,
    StructuredModel,
)


class Answer(BaseModel):
    value: int


MESSAGES = [Message(role=Role.USER, content="question")]


def generate(model: StructuredModel) -> Answer:
    return asyncio.run(model.generate(MESSAGES, Answer))


def test_replays_json_strings_and_dicts_in_order() -> None:
    model = ScriptedModel(['{"value": 1}', {"value": 2}])
    assert generate(model) == Answer(value=1)
    assert generate(model) == Answer(value=2)
    assert model.remaining == 0


def test_records_calls() -> None:
    model = ScriptedModel([{"value": 1}])
    generate(model)
    assert len(model.calls) == 1
    assert model.calls[0].messages == tuple(MESSAGES)
    assert model.calls[0].schema_name == "Answer"


def test_malformed_json_raises_invalid_output() -> None:
    model = ScriptedModel(["{not json"])
    with pytest.raises(InvalidModelOutputError) as excinfo:
        generate(model)
    assert excinfo.value.schema_name == "Answer"
    assert excinfo.value.raw_output == "{not json"
    assert excinfo.value.errors


def test_schema_mismatch_raises_invalid_output_with_field_path() -> None:
    model = ScriptedModel([{"value": "not a number"}])
    with pytest.raises(InvalidModelOutputError) as excinfo:
        generate(model)
    assert excinfo.value.errors[0].startswith("value:")
    assert excinfo.value.raw_output == '{"value": "not a number"}'


def test_scripted_exception_is_raised() -> None:
    model = ScriptedModel([ConnectionError("provider unreachable")])
    with pytest.raises(ConnectionError, match="provider unreachable"):
        generate(model)


def test_exhausted_script_raises() -> None:
    model = ScriptedModel([{"value": 1}], name="planner-script")
    generate(model)
    with pytest.raises(ScriptExhaustedError, match="'planner-script' has 1 response"):
        generate(model)
