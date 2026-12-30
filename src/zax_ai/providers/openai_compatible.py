import json
import math
from collections.abc import Sequence
from typing import Any

import httpx

from zax_ai.providers.base import ChatProvider, Completion, ToolCall


class OpenAICompatibleProvider(ChatProvider):
    """Adapter for APIs implementing the OpenAI chat-completions format."""

    name = "openai_compatible"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        timeout_seconds: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("ZAX_API_KEY is required for this provider")
        if not base_url.startswith(("https://", "http://")):
            raise ValueError("The provider base URL must use HTTP or HTTPS")
        if not model.strip():
            raise ValueError("The provider model name cannot be empty")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Provider timeout must be a finite number greater than zero")

        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.transport = transport

    async def complete(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> Completion:
        request_body: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
        }
        if tools:
            request_body["tools"] = tools
            request_body["tool_choice"] = "auto"

        async with httpx.AsyncClient(
            timeout=self.timeout_seconds,
            transport=self.transport,
        ) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=request_body,
            )
            response.raise_for_status()
            payload = response.json()

        try:
            message = payload["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Unexpected chat completion response") from exc

        raw_calls = message.get("tool_calls") or []
        tool_calls: list[ToolCall] = []
        seen_call_ids: set[str] = set()
        for raw_call in raw_calls:
            try:
                function = raw_call["function"]
                call_id = raw_call["id"]
                name = function["name"]
                arguments = json.loads(function.get("arguments") or "{}")
                if not isinstance(call_id, str) or not call_id:
                    raise ValueError("Tool call ID must be a non-empty string")
                if call_id in seen_call_ids:
                    raise ValueError("Tool call IDs must be unique within a completion")
                seen_call_ids.add(call_id)
                if not isinstance(name, str) or not name:
                    raise ValueError("Tool name must be a non-empty string")
                if not isinstance(arguments, dict):
                    raise ValueError("Tool arguments must be a JSON object")
                tool_calls.append(ToolCall(id=call_id, name=name, arguments=arguments))
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError("Malformed tool call in provider response") from exc

        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise ValueError("Provider message content must be text or null")
        if not content and not tool_calls:
            raise ValueError("The provider returned an empty completion")

        return Completion(content=content, tool_calls=tuple(tool_calls))
