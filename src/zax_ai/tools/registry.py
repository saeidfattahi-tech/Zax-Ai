from collections.abc import Callable
from typing import Any


class ToolRegistry:
    """Explicit allow-list of application functions; never executes dynamic code."""

    def __init__(self) -> None:
        self._tools: dict[str, Callable[..., Any]] = {}

    def register(self, name: str, function: Callable[..., Any]) -> None:
        if not name or not name.strip() or name in self._tools:
            raise ValueError(f"Invalid or duplicate tool name: {name!r}")
        if not callable(function):
            raise TypeError("Tool must be callable")
        self._tools[name] = function

    def list_tools(self) -> list[str]:
        return sorted(self._tools)

    def call(self, name: str, **kwargs: Any) -> Any:
        if name not in self._tools:
            raise KeyError(f"Tool is not registered: {name}")
        return self._tools[name](**kwargs)
