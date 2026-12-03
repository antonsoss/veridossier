"""Environment-based application configuration."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, PositiveInt, model_validator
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
    reranker_enabled: bool = False
    reranker_model_path: Path = Path("models/bge-reranker-v2-m3")
    reranker_candidate_pool_size: int = Field(default=50, ge=5, le=200)
    retrieval_chunk_size_tokens: int = Field(default=300, ge=1)
    retrieval_chunk_overlap_tokens: int = Field(default=60, ge=0)
    llama_command: str = "llama"
    generation_model_ref: str = "ggml-org/Qwen3-1.7B-GGUF:Q4_K_M"
    generation_model_path: Path | None = None
    generation_model_auto_download: bool = False
    generation_grammar_path: Path | None = Path("config/generation-answer.gbnf")
    generation_model_checksum: str | None = None
    generation_max_evidence_passages: int = Field(default=5, ge=1, le=5)
    generation_max_tokens: int = 512
    generation_context_size: int = 4_096
    generation_temperature: float = 0.2
    generation_seed: int = 42
    generation_timeout_seconds: int = 180
    frontend_dist_dir: Path = Path("frontend/dist/frontend/browser")

    @model_validator(mode="after")
    def validate_retrieval_chunking(self) -> "Settings":
        """Require overlap to leave forward progress through each page."""
        if self.retrieval_chunk_overlap_tokens >= self.retrieval_chunk_size_tokens:
            raise ValueError(
                "VERIDOSSIER_RETRIEVAL_CHUNK_OVERLAP_TOKENS must be smaller than "
                "VERIDOSSIER_RETRIEVAL_CHUNK_SIZE_TOKENS."
            )
        return self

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
