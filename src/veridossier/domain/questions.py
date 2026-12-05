"""Question-answering models for local generation."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from veridossier.champion import CONFIG
from veridossier.domain.evidence import EvidenceChunk
from veridossier.language import LanguageCode


QuestionStatus = Literal["answered", "insufficient_evidence", "clarification_needed"]


class ChatTurn(BaseModel):
    """One earlier exchange supplied by the current tab."""

    question: str = Field(min_length=1, max_length=2_000)
    answer: str = Field(min_length=1, max_length=2_000)
    response_language: LanguageCode


class QuestionRequest(BaseModel):
    """Question request scoped to one workspace and optional document filters."""

    workspace_id: str = Field(min_length=1, max_length=120)
    question: str = Field(min_length=1, max_length=2_000)
    response_language: LanguageCode | None = None
    history: list[ChatTurn] | None = Field(default=None, max_length=4)
    agency_filters: list[str] = Field(default_factory=list)
    document_ids: list[str] = Field(default_factory=list)
    limit: int = Field(default=CONFIG["k"], ge=1, le=5)

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        """Reject whitespace-only questions before retrieval or generation."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty.")
        return cleaned


class GeneratedClaim(BaseModel):
    """Claim shape required from the local model before validation."""

    statement: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    quote_id: str | None = None
    quote: str = Field(min_length=1)


class ValidatedClaim(GeneratedClaim):
    """A generated claim after exact quote and source validation."""

    document_title: str
    agency: str
    page_number: int


class GenerationTimings(BaseModel):
    """Millisecond timings surfaced in the Ask UI."""

    retrieval_ms: int
    generation_ms: int
    validation_ms: int
    total_ms: int


class QuestionResponse(BaseModel):
    """Supported answer or abstention returned to Angular."""

    status: QuestionStatus
    response_language: LanguageCode = "en"
    answer: str
    claims: list[ValidatedClaim] = Field(default_factory=list)
    evidence: list[EvidenceChunk] = Field(default_factory=list)
    timings_ms: GenerationTimings
