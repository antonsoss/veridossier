"""Search request and evidence-result models."""

from pydantic import BaseModel, Field, field_validator

from veridossier.champion import CONFIG
from veridossier.language import LanguageCode


class SearchRequest(BaseModel):
    """Hybrid retrieval request scoped to one local workspace."""

    workspace_id: str = Field(min_length=1, max_length=120)
    query: str = Field(min_length=1, max_length=2_000)
    query_language: LanguageCode | None = None
    agency_filters: list[str] = Field(default_factory=list)
    document_ids: list[str] = Field(default_factory=list)
    limit: int = Field(default=CONFIG["k"], ge=1, le=5)

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        """Reject whitespace-only questions before they reach retrieval."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Search query cannot be empty.")
        return cleaned


class SearchResult(BaseModel):
    """One retrieved passage with visible debug ranking signals."""

    chunk_id: str
    document_id: str
    document_title: str
    agency: str
    language: str
    page_number: int
    passage_position: int
    passage_text: str
    semantic_rank: int | None
    keyword_rank: int | None
    hybrid_rank: int
    hybrid_score: float
    reranker_score: float | None = None


class SearchResponse(BaseModel):
    """Hybrid search response returned before answer generation exists."""

    workspace_id: str
    query: str
    results: list[SearchResult] = Field(default_factory=list)
