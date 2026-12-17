"""Tools a worker may call during one attempt (ADR 0010).

A :class:`Tool` declares a name, a description for the model and a Pydantic input model. The
registry validates raw arguments against that model before the tool runs, so a tool only ever sees
typed input. Expected failures are raised as :class:`ToolError`; the worker reports them, and any
other exception, back to the model as text instead of failing the attempt.
"""

import json
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any, ClassVar

from pydantic import BaseModel, JsonValue, ValidationError


class ToolError(Exception):
    """The tool ran and refused or failed in a way the model should hear about."""


class ToolArgumentsError(ToolError):
    """The arguments do not validate against the tool's input model."""

    def __init__(self, tool: str, errors: Sequence[str]) -> None:
        self.tool = tool
        self.errors = tuple(errors)
        super().__init__(f"invalid arguments for {tool}: {'; '.join(self.errors)}")


class Tool[InputT: BaseModel](ABC):
    name: ClassVar[str]
    description: ClassVar[str]
    input_model: type[InputT]

    @abstractmethod
    async def run(self, arguments: InputT) -> JsonValue:
        """Run the tool on validated arguments.

        Raises:
            ToolError: an expected failure to report to the model.
        """

    async def invoke(self, raw_arguments: Mapping[str, JsonValue]) -> JsonValue:
        """Validate ``raw_arguments`` and run the tool.

        Raises:
            ToolArgumentsError: the arguments do not validate.
        """
        try:
            arguments = self.input_model.model_validate(raw_arguments)
        except ValidationError as error:
            raise ToolArgumentsError(
                self.name,
                [
                    f"{'.'.join(str(part) for part in detail['loc']) or '<root>'}: {detail['msg']}"
                    for detail in error.errors(include_url=False)
                ],
            ) from error
        return await self.run(arguments)

    def describe(self) -> str:
        schema = json.dumps(self.input_model.model_json_schema(), sort_keys=True)
        return f"- {self.name}: {self.description}\n  arguments (JSON schema): {schema}"


class ToolRegistry:
    """The tools that exist in one graph, by name."""

    def __init__(self, tools: Iterable[Tool[Any]] = ()) -> None:
        self._tools: dict[str, Tool[Any]] = {}
        for tool in tools:
            if tool.name in self._tools:
                raise ValueError(f"tool '{tool.name}' is registered twice")
            self._tools[tool.name] = tool

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __iter__(self) -> Iterator[Tool[Any]]:
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tools))

    def get(self, name: str) -> Tool[Any]:
        """Raises ``KeyError`` for an unregistered name."""
        return self._tools[name]

    def available(self, names: Iterable[str]) -> tuple[str, ...]:
        """The registered subset of ``names``, in their order."""
        return tuple(name for name in names if name in self._tools)

    def describe(self, names: Iterable[str] | None = None) -> str:
        """Prompt text for ``names`` (default: every tool); unregistered names are skipped."""
        selected = self.names if names is None else self.available(names)
        return "\n".join(self._tools[name].describe() for name in selected)
