from abc import ABC, abstractmethod


class ChatProvider(ABC):
    """Common interface implemented by language-model providers."""

    name: str

    @abstractmethod
    async def generate(self, message: str, *, system_prompt: str) -> str:
        """Generate a response for a single user message."""
