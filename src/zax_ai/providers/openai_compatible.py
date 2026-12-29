import httpx

from zax_ai.providers.base import ChatProvider


class OpenAICompatibleProvider(ChatProvider):
    """Adapter for APIs implementing the OpenAI chat-completions format."""

    name = "openai_compatible"

    def __init__(self, *, api_key: str, base_url: str, model: str) -> None:
        if not api_key.strip():
            raise ValueError("ZAX_API_KEY is required for this provider")
        if not base_url.startswith(("https://", "http://")):
            raise ValueError("The provider base URL must use HTTP or HTTPS")
        if not model.strip():
            raise ValueError("The provider model name cannot be empty")

        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model

    async def generate(self, message: str, *, system_prompt: str) -> str:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": message},
                    ],
                },
            )
            response.raise_for_status()
            payload = response.json()

        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Unexpected chat completion response") from exc

        if not isinstance(content, str) or not content.strip():
            raise ValueError("The provider returned an empty or invalid message")
        return content
