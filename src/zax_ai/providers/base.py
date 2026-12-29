from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolCall:
    """A model-requested call to an explicitly registered application tool."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Completion:
    """Normalized response returned by any chat provider."""

    content: str | None
    tool_calls: tuple[ToolCall, ...] = field(default_factory=tuple)


class ChatProvider(ABC):
    """Provider-neutral interface for chat-completion backends."""

    name: str

    @abstractmethod
    async def complete(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> Completion:
        """Generate a completion, optionally requesting registered tools."""
