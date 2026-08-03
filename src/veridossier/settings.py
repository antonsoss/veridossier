"""Environment-based application configuration."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings that can be overridden with VERIDOSSIER_ environment variables."""

    app_name: str = "VeriDossier"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    mongodb_uri: str = "mongodb://127.0.0.1:27017"
    mongodb_database: str = "veridossier"
    mongodb_timeout_ms: int = 1_000
    zero_egress: bool = True

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="VERIDOSSIER_",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return one validated settings object for the process."""
    return Settings()
