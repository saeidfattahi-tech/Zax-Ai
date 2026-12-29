from collections.abc import Sequence
from typing import Any

from zax_ai.providers.base import ChatProvider, Completion


class MockProvider(ChatProvider):
    """Deterministic provider for local development and orchestration tests."""

    name = "mock"

    def __init__(self, scripted: Sequence[Completion] | None = None) -> None:
        self._scripted = list(scripted or [])

    async def complete(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> Completion:
        del tools
        if self._scripted:
            return self._scripted.pop(0)

        last_user_message = next(
            (
                message["content"]
                for message in reversed(messages)
                if message.get("role") == "user"
            ),
            "",
        )
        return Completion(content=f"ZAX-AI mock response: {last_user_message}")
