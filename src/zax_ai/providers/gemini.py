import json
import math
from collections.abc import Sequence
from typing import Any

import httpx

from zax_ai.providers.base import ChatProvider, Completion, ToolCall


class GeminiProvider(ChatProvider):
    """Native adapter for Google's Gemini generateContent API."""

    name = "gemini"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        model: str,
        timeout_seconds: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("A Gemini API key is required")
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
        system_instruction, contents = self._convert_messages(messages)
        body: dict[str, Any] = {"contents": contents}
        if system_instruction:
            body["systemInstruction"] = {"parts": [{"text": system_instruction}]}
        if tools:
            body["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": item["function"]["name"],
                            "description": item["function"].get("description", ""),
                            "parameters": self._convert_schema(item["function"]["parameters"]),
                        }
                        for item in tools
                    ]
                }
            ]

        async with httpx.AsyncClient(
            timeout=self.timeout_seconds,
            transport=self.transport,
        ) as client:
            response = await client.post(
                f"{self.base_url}/models/{self.model}:generateContent",
                headers={"x-goog-api-key": self.api_key},
                json=body,
            )
            response.raise_for_status()
            payload = response.json()

        try:
            parts = payload["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Unexpected Gemini generateContent response") from exc

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for index, part in enumerate(parts):
            if not isinstance(part, dict):
                raise ValueError("Malformed content part in Gemini response")
            if isinstance(part.get("text"), str):
                text_parts.append(part["text"])
            function_call = part.get("functionCall")
            if function_call is not None:
                if not isinstance(function_call, dict):
                    raise ValueError("Malformed function call in Gemini response")
                name = function_call.get("name")
                arguments = function_call.get("args", {})
                if not isinstance(name, str) or not name or not isinstance(arguments, dict):
                    raise ValueError("Malformed function call in Gemini response")
                tool_calls.append(
                    ToolCall(
                        id=f"gemini_{index}_{name}",
                        name=name,
                        arguments=arguments,
                    )
                )

        content = "".join(text_parts) or None
        if content is None and not tool_calls:
            raise ValueError("Gemini returned an empty completion")
        return Completion(content=content, tool_calls=tuple(tool_calls))

    @classmethod
    def _convert_schema(cls, schema: dict[str, Any]) -> dict[str, Any]:
        """Translate the JSON Schema subset accepted by Gemini function declarations."""
        supported = {
            "type",
            "description",
            "format",
            "nullable",
            "enum",
            "items",
            "properties",
            "required",
            "minimum",
            "maximum",
            "minItems",
            "maxItems",
            "minLength",
            "maxLength",
            "pattern",
        }
        converted: dict[str, Any] = {}
        for key, value in schema.items():
            if key not in supported:
                continue
            if key == "properties" and isinstance(value, dict):
                converted[key] = {
                    name: cls._convert_schema(definition)
                    for name, definition in value.items()
                }
            elif key == "items" and isinstance(value, dict):
                converted[key] = cls._convert_schema(value)
            elif key == "type" and isinstance(value, str):
                converted[key] = {
                    "object": "OBJECT",
                    "array": "ARRAY",
                    "string": "STRING",
                    "integer": "INTEGER",
                    "number": "NUMBER",
                    "boolean": "BOOLEAN",
                }.get(value, value.upper())
            else:
                converted[key] = value
        return converted

    @staticmethod
    def _convert_messages(
        messages: Sequence[dict[str, Any]],
    ) -> tuple[str, list[dict[str, Any]]]:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []

        for message in messages:
            role = message.get("role")
            content = message.get("content") or ""
            if role == "system":
                if content:
                    system_parts.append(str(content))
                continue

            if role == "assistant" and message.get("tool_calls"):
                parts: list[dict[str, Any]] = []
                if content:
                    parts.append({"text": str(content)})
                for call in message["tool_calls"]:
                    function = call["function"]
                    arguments = json.loads(function.get("arguments") or "{}")
                    if not isinstance(arguments, dict):
                        raise ValueError("Tool arguments must be a JSON object")
                    parts.append(
                        {
                            "functionCall": {
                                "name": function["name"],
                                "args": arguments,
                            }
                        }
                    )
                contents.append({"role": "model", "parts": parts})
                continue

            if role == "tool":
                try:
                    result: Any = json.loads(str(content))
                except (TypeError, ValueError):
                    result = {"result": str(content)}
                response_part = {
                    "functionResponse": {
                        "name": message.get("name", "unknown_tool"),
                        "response": {"result": result},
                    }
                }
                if contents and contents[-1]["role"] == "user":
                    contents[-1]["parts"].append(response_part)
                else:
                    contents.append({"role": "user", "parts": [response_part]})
                continue

            if role not in {"user", "assistant"}:
                raise ValueError(f"Unsupported message role for Gemini: {role}")
            contents.append(
                {
                    "role": "user" if role == "user" else "model",
                    "parts": [{"text": str(content)}],
                }
            )

        return "\n\n".join(system_parts), contents
