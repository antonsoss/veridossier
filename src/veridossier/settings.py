"""Environment-based application configuration."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, PositiveInt, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from veridossier import champion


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
    embedding_model_name: str = champion.E5_MODEL
    embedding_model_local_files_only: bool = True
    embedding_model_auto_download: bool = False
    embedding_model_checksum: str | None = None
    embedding_batch_size: int = 32
    semantic_candidate_pool_size: int = 50
    hybrid_rrf_k: int = 60
    analyze_keyword_queries: bool = True
    reranker_enabled: bool = champion.CONFIG.get("reranker_enabled", False)
    reranker_model_path: Path = Path("models/bge-reranker-v2-m3")
    reranker_candidate_pool_size: int = Field(default=50, ge=5, le=200)
    retrieval_chunk_size_tokens: int = Field(default=champion.CONFIG["chunk"], ge=1)
    retrieval_chunk_overlap_tokens: int = Field(default=champion.CONFIG["overlap"], ge=0)
    llama_command: str = "llama"
    generation_model_ref: str = champion.QWEN_REF
    generation_model_path: Path | None = None
    generation_model_auto_download: bool = False
    generation_grammar_path: Path | None = Path("config/generation-answer.gbnf")
    generation_model_checksum: str | None = None
    generation_max_evidence_passages: int = Field(default=champion.CONFIG["k"], ge=1, le=5)
    generation_max_tokens: int = champion.CONFIG["output"]
    generation_context_size: int = champion.CONFIG["context"]
    generation_temperature: float = champion.CONFIG["temperature"]
    generation_seed: int = champion.CONFIG["seed"]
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
    def local_generation_model(self) -> Path | None:
        """Prefer an explicit GGUF, then the installed or cached champion."""
        if self.generation_model_path is not None:
            return self.generation_model_path
        if self.generation_model_ref != champion.QWEN_REF:
            return None
        if champion.QWEN_PATH.is_file():
            return champion.QWEN_PATH
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(
            champion.QWEN_REPO, champion.QWEN_FILENAME, revision=champion.QWEN_REVISION,
        )
        return Path(cached) if isinstance(cached, str) else champion.QWEN_PATH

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
