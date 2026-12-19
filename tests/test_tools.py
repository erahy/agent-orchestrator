"""Calculator and tool registry: what is evaluated, what is refused, how arguments are checked."""

import asyncio
import json
import math

import pytest
from pydantic import BaseModel, JsonValue

from orchestrator.tools import (
    Calculator,
    Tool,
    ToolArgumentsError,
    ToolError,
    ToolRegistry,
    default_tools,
    evaluate,
)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("1 + 2 * 3", 7),
        ("(1200 - 150) * 12", 12600),
        ("7 / 2", 3.5),
        ("7 // 2", 3),
        ("-7 % 3", 2),
        ("2 ** 10", 1024),
        ("2 ** -1", 0.5),
        ("-(3)", -3),
        ("+4", 4),
        ("1.5e3 + 0.25", 1500.25),
        ("abs(-4.5)", 4.5),
        ("round(2.675, 2)", 2.67),
        ("round(7.6)", 8),
        ("min(3, 1, 2)", 1),
        ("max(3, 1.5)", 3),
        ("sqrt(16)", 4.0),
        ("  10 - 3  ", 7),
    ],
)
def test_evaluates_allowed_arithmetic(expression: str, expected: float) -> None:
    result = evaluate(expression)
    assert result == expected
    assert type(result) is type(expected)


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("__import__('os').getcwd()", "unsupported syntax"),
        ("open('x')", "unknown function open()"),
        ("x + 1", "unsupported syntax"),
        ("(1).bit_length()", "unsupported syntax"),
        ("[1, 2]", "unsupported syntax"),
        ("'a' * 3", "unsupported syntax"),
        ("True + 1", "booleans"),
        ("1 < 2", "unsupported syntax"),
        ("lambda: 1", "unsupported syntax"),
        ("1 +", "not an arithmetic expression"),
        ("1; 2", "not an arithmetic expression"),
        ("1 / 0", "division by zero"),
        ("5 % 0", "division by zero"),
        ("0 ** -1", "negative power"),
        ("2 ** 101", "exponent 101"),
        ("(10 ** 100) ** 100", "larger than 1024 bits"),
        ("9 ** 9 ** 9", "exponent"),
        ("10.0 ** 100 * 1e300", "not a finite number"),
        ("(-8) ** 0.5", "not a real number"),
        ("sqrt(-1)", "negative"),
        ("min(1)", "wrong arguments for min()"),
        ("round(1.5, 2, 3)", "wrong arguments for round()"),
        ("abs(x=1)", "unsupported syntax"),
        ("1j", "unsupported syntax"),
    ],
)
def test_refuses_everything_else(expression: str, message: str) -> None:
    with pytest.raises(ToolError, match=message.replace("(", r"\(").replace(")", r"\)")):
        evaluate(expression)


def test_long_expressions_are_refused_before_parsing() -> None:
    with pytest.raises(ToolError, match="longer than 200"):
        evaluate("1+" * 100 + "1")


def test_large_but_bounded_integers_are_exact() -> None:
    assert evaluate("2 ** 100") == 2**100
    assert evaluate("(2 ** 100) * (2 ** 100)") == 2**200


def test_calculator_returns_a_json_object() -> None:
    result = asyncio.run(Calculator().invoke({"expression": "(3 + 4) * 2"}))
    assert result == {"value": 14}
    assert json.loads(json.dumps(result)) == result


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ({}, "expression: Field required"),
        ({"expression": ""}, "expression: String should have at least 1 character"),
        ({"expression": 3}, "expression: Input should be a valid string"),
        ({"expression": "1", "mode": "fast"}, "mode: Extra inputs are not permitted"),
    ],
)
def test_arguments_are_validated_before_the_tool_runs(
    arguments: dict[str, JsonValue], error: str
) -> None:
    with pytest.raises(ToolArgumentsError) as caught:
        asyncio.run(Calculator().invoke(arguments))
    assert caught.value.tool == "calculator"
    assert caught.value.errors == (error,)


def test_description_names_the_tool_and_its_argument_schema() -> None:
    text = Calculator().describe()
    assert text.startswith("- calculator: Evaluates one arithmetic expression")
    assert '"expression"' in text
    assert '"additionalProperties": false' in text


class EchoInput(BaseModel):
    text: str


class Echo(Tool[EchoInput]):
    name = "echo"
    description = "Returns its input."
    input_model = EchoInput

    async def run(self, arguments: EchoInput) -> JsonValue:
        return arguments.text


def test_registry_lookup_and_filtering() -> None:
    registry = ToolRegistry([Calculator(), Echo()])

    assert registry.names == ("calculator", "echo")
    assert "echo" in registry
    assert "search" not in registry
    assert len(registry) == 2
    assert registry.available(["search", "echo", "calculator"]) == ("echo", "calculator")
    assert registry.describe(["echo", "search"]).startswith("- echo: Returns its input.")
    assert isinstance(registry.get("calculator"), Calculator)
    with pytest.raises(KeyError):
        registry.get("search")


def test_registry_refuses_duplicate_names() -> None:
    with pytest.raises(ValueError, match="registered twice"):
        ToolRegistry([Calculator(), Calculator()])


def test_default_tools_are_the_two_offline_ones() -> None:
    assert default_tools().names == ("calculator", "date_calculator")


def test_float_results_stay_finite() -> None:
    assert math.isfinite(evaluate("1e308 * 1.0"))
