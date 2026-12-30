import pytest
from pydantic import ValidationError

from zax_ai.config import Settings


def test_api_server_key_rejects_weak_secrets() -> None:
    with pytest.raises(ValidationError, match="at least 32 characters"):
        Settings(api_server_key="short-secret")


def test_provider_setting_rejects_unknown_provider() -> None:
    with pytest.raises(ValidationError, match="provider"):
        Settings(provider="unknown-provider")
