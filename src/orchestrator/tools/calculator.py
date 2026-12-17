"""Arithmetic over a parsed expression. Never calls ``eval``.

The expression is parsed with :mod:`ast` and only a small set of nodes is evaluated: numbers,
``+ - * / // % **``, unary signs, parentheses and the functions ``abs``, ``round``, ``min``,
``max`` and ``sqrt``. Every intermediate result is bounded, so one call cannot exhaust memory or
time: integers above :data:`MAX_INT_BITS` bits, exponents above :data:`MAX_EXPONENT` and
non-finite floats are refused.
"""

import ast
import math
import operator
from collections.abc import Callable
from typing import Annotated, Final

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints

from orchestrator.tools.base import Tool, ToolError

MAX_EXPRESSION_LENGTH: Final = 200
MAX_INT_BITS: Final = 1024
MAX_EXPONENT: Final = 100

type Number = int | float

_BINARY: Final[dict[type[ast.operator], Callable[[Number, Number], Number]]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


_FUNCTIONS: Final = ("abs", "round", "min", "max", "sqrt")


class CalculatorInput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    expression: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_EXPRESSION_LENGTH),
    ] = Field(description="Arithmetic expression, e.g. '(1200 - 150) * 12 / 100'.")


class Calculator(Tool[CalculatorInput]):
    name = "calculator"
    description = (
        "Evaluates one arithmetic expression exactly: numbers, + - * / // % **, parentheses and "
        'abs, round, min, max, sqrt. Returns {"value": number}.'
    )
    input_model = CalculatorInput

    async def run(self, arguments: CalculatorInput) -> JsonValue:
        return {"value": evaluate(arguments.expression)}


def evaluate(expression: str) -> Number:
    """Evaluate ``expression``.

    Raises:
        ToolError: the expression is too long, does not parse, uses anything outside the allowed
            set, divides by zero or produces a result outside the bounds.
    """
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ToolError(f"expression is longer than {MAX_EXPRESSION_LENGTH} characters")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as error:
        raise ToolError(f"not an arithmetic expression: {error.msg}") from error
    return _eval(tree.body)


def _eval(node: ast.expr) -> Number:
    match node:
        case ast.Constant(value=bool()):
            raise ToolError("booleans are not numbers here")
        case ast.Constant(value=int() | float() as value):
            return _checked(value)
        case ast.UnaryOp(op=ast.USub(), operand=operand):
            return _checked(-_eval(operand))
        case ast.UnaryOp(op=ast.UAdd(), operand=operand):
            return _eval(operand)
        case ast.BinOp(left=left, op=ast.Pow(), right=right):
            return _power(_eval(left), _eval(right))
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _BINARY:
            try:
                return _checked(_BINARY[type(op)](_eval(left), _eval(right)))
            except ZeroDivisionError as error:
                raise ToolError("division by zero") from error
        case ast.Call(func=ast.Name(id=name), args=args, keywords=[]):
            if name not in _FUNCTIONS:
                raise ToolError(f"unknown function {name}(); allowed: {', '.join(_FUNCTIONS)}")
            return _call(name, [_eval(arg) for arg in args])
    raise ToolError(f"unsupported syntax: {ast.unparse(node)!r}")


def _power(base: Number, exponent: Number) -> Number:
    if abs(exponent) > MAX_EXPONENT:
        raise ToolError(f"exponent {exponent} is outside -{MAX_EXPONENT}..{MAX_EXPONENT}")
    if (
        isinstance(base, int)
        and isinstance(exponent, int)
        and exponent > 0
        and max(base.bit_length(), 1) * exponent > MAX_INT_BITS * 2
    ):
        raise ToolError(f"result is larger than {MAX_INT_BITS} bits")
    try:
        result = base**exponent
    except ZeroDivisionError as error:
        raise ToolError("zero cannot be raised to a negative power") from error
    except OverflowError as error:
        raise ToolError("result is too large") from error
    if isinstance(result, complex):
        raise ToolError("result is not a real number")
    return _checked(result)


def _call(name: str, args: list[Number]) -> Number:
    match name, args:
        case "abs", [value]:
            return abs(value)
        case "round", [value]:
            return _checked(round(value))
        case "round", [value, int() as digits] if -20 <= digits <= 20:
            return _checked(round(value, digits))
        case "sqrt", [value]:
            if value < 0:
                raise ToolError("sqrt of a negative number")
            return _checked(math.sqrt(value))
        case (("min" | "max"), [_, _, *_]):
            return min(args) if name == "min" else max(args)
    raise ToolError(f"wrong arguments for {name}(): {len(args)} given")


def _checked(value: Number) -> Number:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ToolError("result is not a finite number")
    elif value.bit_length() > MAX_INT_BITS:
        raise ToolError(f"result is larger than {MAX_INT_BITS} bits")
    return value
