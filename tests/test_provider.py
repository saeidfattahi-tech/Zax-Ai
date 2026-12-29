import pytest

from zax_ai.providers.openai_compatible import OpenAICompatibleProvider


def test_provider_requires_api_key() -> None:
    with pytest.raises(ValueError, match="ZAX_API_KEY"):
        OpenAICompatibleProvider(
            api_key=" ",
            base_url="https://api.example.com/v1",
            model="example-model",
        )


def test_provider_rejects_invalid_base_url() -> None:
    with pytest.raises(ValueError, match="HTTP or HTTPS"):
        OpenAICompatibleProvider(
            api_key="test-key",
            base_url="ftp://api.example.com",
            model="example-model",
        )


def test_provider_rejects_empty_model() -> None:
    with pytest.raises(ValueError, match="model name"):
        OpenAICompatibleProvider(
            api_key="test-key",
            base_url="https://api.example.com/v1",
            model=" ",
        )


def test_provider_normalizes_base_url() -> None:
    provider = OpenAICompatibleProvider(
        api_key="test-key",
        base_url="https://api.example.com/v1/",
        model="example-model",
    )

    assert provider.base_url == "https://api.example.com/v1"


def test_provider_parses_tool_calls() -> None:
    import asyncio
    import json

    import httpx

    from zax_ai.providers.base import ToolCall

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["model"] == "example-model"
        assert body["tools"][0]["function"]["name"] == "sum"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "sum",
                                        "arguments": '{"left":2,"right":3}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        )

    provider = OpenAICompatibleProvider(
        api_key="test-key",
        base_url="https://api.example.com/v1",
        model="example-model",
        transport=httpx.MockTransport(handler),
    )
    completion = asyncio.run(
        provider.complete(
            [{"role": "user", "content": "add 2 and 3"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "sum",
                        "parameters": {"type": "object"},
                    },
                }
            ],
        )
    )

    assert completion.content is None
    assert completion.tool_calls == (
        ToolCall(id="call_1", name="sum", arguments={"left": 2, "right": 3}),
    )



@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("-inf"), float("nan")])
def test_provider_rejects_non_finite_or_non_positive_timeout(timeout: float) -> None:
    with pytest.raises(ValueError, match="finite number"):
        OpenAICompatibleProvider(
            api_key="test-key",
            base_url="https://api.example.com/v1",
            model="example-model",
            timeout_seconds=timeout,
        )


def test_provider_rejects_duplicate_tool_call_ids() -> None:
    import asyncio
    import httpx

    payload = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "duplicate",
                            "function": {"name": "alpha", "arguments": "{}"},
                        },
                        {
                            "id": "duplicate",
                            "function": {"name": "beta", "arguments": "{}"},
                        },
                    ],
                }
            }
        ]
    }
    provider = OpenAICompatibleProvider(
        api_key="test-key",
        base_url="https://api.example.com/v1",
        model="example-model",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload)),
    )

    with pytest.raises(ValueError, match="Malformed tool call"):
        asyncio.run(provider.complete([{"role": "user", "content": "run"}]))
