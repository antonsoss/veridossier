"""Environment-based application configuration."""

from functools import lru_cache
from pathlib import Path

from pydantic import PositiveInt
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
    ocr_model_dir: Path = Path("models/paddleocr")
    ocr_timeout_seconds: PositiveInt = 600
    zero_egress: bool = True
    enforce_loopback_only: bool = True
    retain_query_text: bool = False
    embedding_model_name: str = "intfloat/multilingual-e5-small"
    embedding_model_local_files_only: bool = True
    embedding_model_auto_download: bool = False
    embedding_model_checksum: str | None = None
    embedding_batch_size: int = 32
    semantic_candidate_pool_size: int = 50
    hybrid_rrf_k: int = 60
    llama_command: str = "llama"
    generation_model_ref: str = "Qwen/Qwen3-4B-GGUF:Q4_K_M"
    generation_model_path: Path | None = None
    generation_model_auto_download: bool = False
    generation_model_checksum: str | None = None
    generation_max_evidence_passages: int = 6
    generation_max_passage_chars: int = 1_200
    generation_max_tokens: int = 900
    generation_context_size: int = 8_192
    generation_temperature: float = 0.2
    generation_timeout_seconds: int = 180
    frontend_dist_dir: Path = Path("frontend/dist/frontend/browser")

    @property
    def document_storage_dir(self) -> Path:
        """Return the local directory used for uploaded PDFs."""
        return self.runtime_data_dir / "documents"

    @property
    def vector_index_dir(self) -> Path:
        """Return the local directory used for rebuildable FAISS indexes."""
        return self.runtime_data_dir / "vector_indexes"

    @property
    def model_checksum_manifest_path(self) -> Path:
        """Return the ignored local manifest used to record approved model checksums."""
        return self.runtime_data_dir / "model_checksums.json"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="VERIDOSSIER_",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return one validated settings object for the process."""
    return Settings()
