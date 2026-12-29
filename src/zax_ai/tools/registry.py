import asyncio
import copy
import inspect
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jsonschema

_TOOL_NAME = re.compile(r"^[a-zA-Z][a-zA-Z0-9_-]{0,63}$")
_DEFAULT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {},
    "additionalProperties": False,
}


class ToolError(Exception):
    """Base exception for safe tool-registry failures."""


class ToolNotFoundError(ToolError, KeyError):
    """Raised when a model requests a tool that is not allow-listed."""


class ToolArgumentsError(ToolError):
    """Raised when tool arguments do not match the declared JSON Schema."""


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]
    timeout_seconds: float


class ToolRegistry:
    """Allow-listed tools with JSON Schema validation and bounded execution."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(
        self,
        name: str,
        function: Callable[..., Any],
        *,
        description: str = "",
        parameters: dict[str, Any] | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        if not isinstance(name, str) or not _TOOL_NAME.fullmatch(name):
            raise ValueError("Tool name must be 1-64 safe identifier characters")
        if name in self._tools:
            raise ValueError(f"Invalid or duplicate tool name: {name!r}")
        if not callable(function):
            raise TypeError("Tool must be callable")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Tool timeout must be a finite number greater than zero")

        if parameters is not None and not isinstance(parameters, dict):
            raise TypeError("Tool parameters schema must be a dictionary")
        schema = (
            copy.deepcopy(parameters)
            if parameters is not None
            else copy.deepcopy(_DEFAULT_SCHEMA)
        )
        jsonschema.Draft202012Validator.check_schema(schema)
        if schema.get("type") != "object":
            raise ValueError("Tool parameters schema must describe a JSON object")

        self._tools[name] = ToolDefinition(
            name=name,
            description=description,
            parameters=schema,
            handler=function,
            timeout_seconds=timeout_seconds,
        )

    def list_tools(self) -> list[str]:
        return sorted(self._tools)

    def openai_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": item.name,
                    "description": item.description,
                    "parameters": copy.deepcopy(item.parameters),
                },
            }
            for item in sorted(self._tools.values(), key=lambda tool: tool.name)
        ]

    def call(self, name: str, **kwargs: Any) -> Any:
        """Synchronous compatibility helper; async handlers use execute()."""
        definition = self._get(name)
        self._validate(definition, kwargs)
        if inspect.iscoroutinefunction(definition.handler):
            raise TypeError("Use execute() for asynchronous tools")
        return definition.handler(**kwargs)

    async def execute(self, name: str, arguments: dict[str, Any]) -> Any:
        definition = self._get(name)
        self._validate(definition, arguments)

        async def invoke() -> Any:
            if inspect.iscoroutinefunction(definition.handler):
                return await definition.handler(**arguments)
            result = await asyncio.to_thread(definition.handler, **arguments)
            if inspect.isawaitable(result):
                return await result
            return result

        try:
            return await asyncio.wait_for(
                invoke(),
                timeout=definition.timeout_seconds,
            )
        except TimeoutError as exc:
            raise ToolError(f"Tool '{name}' exceeded its execution time limit") from exc
        except ToolError:
            raise
        except Exception as exc:
            raise ToolError(f"Tool '{name}' execution failed") from exc

    def _get(self, name: str) -> ToolDefinition:
        if not isinstance(name, str):
            raise ToolNotFoundError("Tool name must be a string")
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ToolNotFoundError(f"Tool is not registered: {name}") from exc

    @staticmethod
    def _validate(definition: ToolDefinition, arguments: dict[str, Any]) -> None:
        try:
            jsonschema.Draft202012Validator(definition.parameters).validate(arguments)
        except jsonschema.ValidationError as exc:
            raise ToolArgumentsError(f"Invalid arguments for tool '{definition.name}'") from exc
