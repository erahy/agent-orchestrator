import asyncio
from collections.abc import Sequence

import pytest
from pydantic import BaseModel

from orchestrator.providers import (
    Delayed,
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


def key_from_content(messages: Sequence[Message], schema_name: str) -> str:
    return messages[-1].content


def ask(key: str) -> list[Message]:
    return [Message(role=Role.USER, content=key)]


class TestKeyedScripts:
    def test_each_key_replays_its_own_script_in_order(self) -> None:
        model = ScriptedModel.keyed(
            {"a": [{"value": 1}, {"value": 2}], "b": [{"value": 10}]}, key=key_from_content
        )

        async def interleaved() -> list[int]:
            return [(await model.generate(ask(key), Answer)).value for key in ["b", "a", "a"]]

        assert asyncio.run(interleaved()) == [10, 1, 2]
        assert model.remaining == 0
        assert [call.key for call in model.calls] == ["b", "a", "a"]
        assert len(model.calls_for("a")) == 2

    def test_concurrent_callers_get_their_own_responses_whatever_the_finish_order(
        self,
    ) -> None:
        # "slow" is called first but finishes last; call order would hand it the wrong answer.
        model = ScriptedModel.keyed(
            {"slow": [Delayed(0.05, {"value": 1})], "fast": [{"value": 2}]},
            key=key_from_content,
        )

        async def both() -> list[Answer]:
            return list(
                await asyncio.gather(
                    model.generate(ask("slow"), Answer), model.generate(ask("fast"), Answer)
                )
            )

        assert asyncio.run(both()) == [Answer(value=1), Answer(value=2)]

    def test_unknown_key_raises(self) -> None:
        model = ScriptedModel.keyed({"a": [{"value": 1}]}, key=key_from_content, name="w")
        with pytest.raises(ScriptExhaustedError, match="'w' has no script for key 'zz'"):
            asyncio.run(model.generate(ask("zz"), Answer))

    def test_exhausting_one_key_does_not_affect_others(self) -> None:
        model = ScriptedModel.keyed(
            {"a": [{"value": 1}], "b": [{"value": 2}]}, key=key_from_content
        )
        asyncio.run(model.generate(ask("a"), Answer))
        with pytest.raises(ScriptExhaustedError, match=r"1 response\(s\) for key 'a'"):
            asyncio.run(model.generate(ask("a"), Answer))
        assert model.remaining_for("a") == 0
        assert model.remaining_for("b") == 1
        assert asyncio.run(model.generate(ask("b"), Answer)) == Answer(value=2)

    def test_single_script_calls_have_no_key(self) -> None:
        model = ScriptedModel([{"value": 1}])
        generate(model)
        assert model.calls[0].key is None


class TestDelayed:
    def test_waits_then_returns_the_wrapped_response(self) -> None:
        model = ScriptedModel([Delayed(0.01, {"value": 3})])
        assert generate(model) == Answer(value=3)

    def test_delayed_exception_is_raised(self) -> None:
        model = ScriptedModel([Delayed(0.0, ConnectionError("late failure"))])
        with pytest.raises(ConnectionError, match="late failure"):
            generate(model)

    def test_negative_delay_rejected(self) -> None:
        with pytest.raises(ValueError, match="must not be negative"):
            Delayed(-1, {"value": 1})
