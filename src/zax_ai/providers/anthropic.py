import json
import math
from collections.abc import Sequence
from typing import Any

import httpx

from zax_ai.providers.base import ChatProvider, Completion, ToolCall


class AnthropicProvider(ChatProvider):
    """Native adapter for Anthropic's Messages API."""

    name = "anthropic"
    api_version = "2023-06-01"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.anthropic.com/v1",
        model: str,
        timeout_seconds: float = 60.0,
        max_tokens: int = 1024,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("An Anthropic API key is required")
        if not base_url.startswith(("https://", "http://")):
            raise ValueError("The provider base URL must use HTTP or HTTPS")
        if not model.strip():
            raise ValueError("The provider model name cannot be empty")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Provider timeout must be a finite number greater than zero")
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")

        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_tokens = max_tokens
        self.transport = transport

    async def complete(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> Completion:
        system, converted_messages = self._convert_messages(messages)
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": converted_messages,
        }
        if system:
            body["system"] = system
        if tools:
            body["tools"] = [
                {
                    "name": item["function"]["name"],
                    "description": item["function"].get("description", ""),
                    "input_schema": item["function"]["parameters"],
                }
                for item in tools
            ]

        async with httpx.AsyncClient(
            timeout=self.timeout_seconds,
            transport=self.transport,
        ) as client:
            response = await client.post(
                f"{self.base_url}/messages",
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": self.api_version,
                    "content-type": "application/json",
                },
                json=body,
            )
            response.raise_for_status()
            payload = response.json()

        blocks = payload.get("content")
        if not isinstance(blocks, list):
            raise ValueError("Unexpected Anthropic Messages response")

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        seen_ids: set[str] = set()
        for block in blocks:
            if not isinstance(block, dict):
                raise ValueError("Malformed content block in Anthropic response")
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                call_id = block.get("id")
                name = block.get("name")
                arguments = block.get("input")
                if (
                    not isinstance(call_id, str)
                    or not call_id
                    or call_id in seen_ids
                    or not isinstance(name, str)
                    or not name
                    or not isinstance(arguments, dict)
                ):
                    raise ValueError("Malformed tool call in Anthropic response")
                seen_ids.add(call_id)
                tool_calls.append(ToolCall(id=call_id, name=name, arguments=arguments))

        content = "".join(text_parts) or None
        if content is None and not tool_calls:
            raise ValueError("Anthropic returned an empty completion")
        return Completion(content=content, tool_calls=tuple(tool_calls))

    @staticmethod
    def _convert_messages(
        messages: Sequence[dict[str, Any]],
    ) -> tuple[str, list[dict[str, Any]]]:
        system_parts: list[str] = []
        converted: list[dict[str, Any]] = []

        for message in messages:
            role = message.get("role")
            content = message.get("content") or ""
            if role == "system":
                if content:
                    system_parts.append(str(content))
                continue

            if role == "assistant" and message.get("tool_calls"):
                blocks: list[dict[str, Any]] = []
                if content:
                    blocks.append({"type": "text", "text": str(content)})
                for call in message["tool_calls"]:
                    function = call["function"]
                    arguments = json.loads(function.get("arguments") or "{}")
                    if not isinstance(arguments, dict):
                        raise ValueError("Tool arguments must be a JSON object")
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": call["id"],
                            "name": function["name"],
                            "input": arguments,
                        }
                    )
                converted.append({"role": "assistant", "content": blocks})
                continue

            if role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": message.get("tool_call_id", ""),
                    "content": str(content),
                }
                if converted and converted[-1]["role"] == "user":
                    converted[-1]["content"].append(block)
                else:
                    converted.append({"role": "user", "content": [block]})
                continue

            if role not in {"user", "assistant"}:
                raise ValueError(f"Unsupported message role for Anthropic: {role}")
            converted.append({"role": role, "content": str(content)})

        return "\n\n".join(system_parts), converted
