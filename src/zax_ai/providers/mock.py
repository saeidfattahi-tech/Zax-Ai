from zax_ai.providers.base import ChatProvider


class MockProvider(ChatProvider):
    """Deterministic provider for local development and tests."""

    name = "mock"

    async def generate(self, message: str, *, system_prompt: str) -> str:
        del system_prompt
        return f"ZAX-AI mock response: {message}"
