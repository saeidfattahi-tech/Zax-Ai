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
