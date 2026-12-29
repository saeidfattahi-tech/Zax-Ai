import asyncio
import json

import httpx
import pytest

from zax_ai.api import build_provider
from zax_ai.config import Settings
from zax_ai.providers.anthropic import AnthropicProvider
from zax_ai.providers.base import ToolCall
from zax_ai.providers.gemini import GeminiProvider


def test_anthropic_provider_maps_native_tools_and_responses() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert request.url.path == "/v1/messages"
        assert request.headers["x-api-key"] == "anthropic-test-key"
        assert request.headers["anthropic-version"] == "2023-06-01"
        assert body["system"] == "Be concise."
        assert body["tools"][0]["name"] == "sum"
        assert body["tools"][0]["input_schema"]["type"] == "object"
        return httpx.Response(
            200,
            json={
                "content": [
                    {"type": "text", "text": "I will calculate."},
                    {
                        "type": "tool_use",
                        "id": "toolu_123",
                        "name": "sum",
                        "input": {"left": 2, "right": 3},
                    },
                ]
            },
        )

    provider = AnthropicProvider(
        api_key="anthropic-test-key",
        base_url="https://api.anthropic.com/v1",
        model="claude-test",
        transport=httpx.MockTransport(handler),
    )
    completion = asyncio.run(
        provider.complete(
            [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Add 2 and 3."},
            ],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "sum",
                        "description": "Add two values.",
                        "parameters": {"type": "object"},
                    },
                }
            ],
        )
    )

    assert completion.content == "I will calculate."
    assert completion.tool_calls == (
        ToolCall(id="toolu_123", name="sum", arguments={"left": 2, "right": 3}),
    )


def test_anthropic_converts_assistant_tool_calls_and_results() -> None:
    system, messages = AnthropicProvider._convert_messages(
        [
            {"role": "system", "content": "System prompt"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "toolu_1",
                        "function": {
                            "name": "sum",
                            "arguments": '{"left":2,"right":3}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "toolu_1",
                "name": "sum",
                "content": "5",
            },
        ]
    )

    assert system == "System prompt"
    assert messages[0]["content"][0]["type"] == "tool_use"
    assert messages[1]["content"][0]["type"] == "tool_result"
    assert messages[1]["content"][0]["tool_use_id"] == "toolu_1"


def test_gemini_provider_maps_native_function_calls_and_schema() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert request.url.path == "/v1beta/models/gemini-test:generateContent"
        assert request.headers["x-goog-api-key"] == "gemini-test-key"
        assert body["systemInstruction"]["parts"][0]["text"] == "Be concise."
        schema = body["tools"][0]["functionDeclarations"][0]["parameters"]
        assert schema["properties"]["left"]["type"] == "INTEGER"
        assert "additionalProperties" not in schema
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "I will calculate."},
                                {
                                    "functionCall": {
                                        "name": "sum",
                                        "args": {"left": 2, "right": 3},
                                    }
                                },
                            ]
                        }
                    }
                ]
            },
        )

    provider = GeminiProvider(
        api_key="gemini-test-key",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model="gemini-test",
        transport=httpx.MockTransport(handler),
    )
    completion = asyncio.run(
        provider.complete(
            [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Add 2 and 3."},
            ],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "sum",
                        "description": "Add two values.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "left": {"type": "integer"},
                                "right": {"type": "integer"},
                            },
                            "required": ["left", "right"],
                            "additionalProperties": False,
                        },
                    },
                }
            ],
        )
    )

    assert completion.content == "I will calculate."
    assert completion.tool_calls[0].name == "sum"
    assert completion.tool_calls[0].arguments == {"left": 2, "right": 3}


def test_gemini_groups_function_results_and_system_instruction() -> None:
    system, contents = GeminiProvider._convert_messages(
        [
            {"role": "system", "content": "System prompt"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "function": {"name": "first", "arguments": "{}"},
                    },
                    {
                        "id": "call_2",
                        "function": {"name": "second", "arguments": "{}"},
                    },
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "first",
                "content": '{"ok":true}',
            },
            {
                "role": "tool",
                "tool_call_id": "call_2",
                "name": "second",
                "content": '{"value":2}',
            },
        ]
    )

    assert system == "System prompt"
    assert contents[0]["role"] == "model"
    assert len(contents[0]["parts"]) == 2
    assert contents[1]["role"] == "user"
    assert len(contents[1]["parts"]) == 2


@pytest.mark.parametrize(
    ("provider_name", "expected_type", "expected_url"),
    [
        ("anthropic", AnthropicProvider, "https://api.anthropic.com/v1"),
        (
            "gemini",
            GeminiProvider,
            "https://generativelanguage.googleapis.com/v1beta",
        ),
    ],
)
def test_provider_factory_selects_native_provider(
    provider_name: str,
    expected_type: type,
    expected_url: str,
) -> None:
    provider = build_provider(
        Settings(
            provider=provider_name,
            api_key="provider-test-key",
            model="provider-test-model",
        )
    )

    assert isinstance(provider, expected_type)
    assert provider.base_url == expected_url
