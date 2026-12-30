from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "ZAX-AI"
    provider: Literal["mock", "openai_compatible", "anthropic", "gemini"] = "mock"
    model: str = "mock-model"
    api_key: str = ""
    api_server_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    database_path: str = "./zax_ai.db"
    max_tool_rounds: int = Field(default=4, ge=0, le=12)
    history_limit: int = Field(default=40, ge=1, le=200)
    provider_timeout_seconds: float = Field(default=60.0, gt=0, le=300)

    @field_validator("api_server_key")
    @classmethod
    def validate_api_server_key(cls, value: str) -> str:
        normalized = value.strip()
        if normalized and len(normalized) < 32:
            raise ValueError("ZAX_API_SERVER_KEY must contain at least 32 characters")
        return normalized

    model_config = SettingsConfigDict(
        env_prefix="ZAX_",
        env_file=".env",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
