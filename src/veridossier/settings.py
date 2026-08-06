"""Environment-based application configuration."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings that can be overridden with VERIDOSSIER_ environment variables."""

    app_name: str = "VeriDossier"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    mongodb_uri: str = "mongodb://127.0.0.1:27017"
    mongodb_database: str = "veridossier"
    mongodb_timeout_ms: int = 1_000
    runtime_data_dir: Path = Path("runtime_data")
    default_workspace_id: str = "demo"
    max_pdf_upload_mb: int = 25
    zero_egress: bool = True

    @property
    def document_storage_dir(self) -> Path:
        """Return the local directory used for uploaded PDFs."""
        return self.runtime_data_dir / "documents"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="VERIDOSSIER_",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return one validated settings object for the process."""
    return Settings()
