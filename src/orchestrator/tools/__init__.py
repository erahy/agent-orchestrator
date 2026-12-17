"""Tools workers can call during an attempt (ADR 0010)."""

from orchestrator.tools.base import Tool, ToolArgumentsError, ToolError, ToolRegistry
from orchestrator.tools.calculator import Calculator, CalculatorInput, evaluate


def default_tools() -> ToolRegistry:
    """The built-in tools: offline and free of side effects."""
    return ToolRegistry([Calculator()])


__all__ = [
    "Calculator",
    "CalculatorInput",
    "Tool",
    "ToolArgumentsError",
    "ToolError",
    "ToolRegistry",
    "default_tools",
    "evaluate",
]
