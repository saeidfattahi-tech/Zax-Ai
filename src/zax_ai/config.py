from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "ZAX-AI"
    provider: str = "mock"
    model: str = "mock-model"
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    database_path: str = "./zax_ai.db"

    model_config = SettingsConfigDict(
        env_prefix="ZAX_",
        env_file=".env",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
