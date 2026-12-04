"""Cross-agency comparison request and response models."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from veridossier.champion import CONFIG
from veridossier.domain.evidence import EvidenceChunk
from veridossier.domain.questions import ValidatedClaim
from veridossier.language import LanguageCode


ComparisonStatus = Literal["supported", "insufficient_evidence"]


class ComparisonRequest(BaseModel):
    """Question request evaluated separately for each selected agency."""

    workspace_id: str = Field(default="demo", min_length=1, max_length=120)
    question: str = Field(min_length=1, max_length=2_000)
    response_language: LanguageCode | None = None
    agencies: list[str] = Field(default_factory=lambda: ["Health Canada", "FDA", "EMA"], min_length=1)
    document_ids: list[str] = Field(default_factory=list)
    limit: int = Field(default=CONFIG["k"], ge=1, le=5)

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        """Reject whitespace-only comparison questions."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty.")
        return cleaned

    @field_validator("agencies")
    @classmethod
    def normalize_agencies(cls, values: list[str]) -> list[str]:
        """Trim agencies and remove duplicates while preserving user order."""
        agencies: list[str] = []
        seen = set()
        for value in values:
            agency = value.strip()
            if not agency or agency in seen:
                continue
            agencies.append(agency)
            seen.add(agency)
        if not agencies:
            raise ValueError("Select at least one agency.")
        return agencies


class AgencyComparison(BaseModel):
    """One agency-specific finding with citations and retrieved evidence."""

    agency: str
    finding: str | None
    abstention_reason: str | None = None
    status: ComparisonStatus
    citations: list[ValidatedClaim] = Field(default_factory=list)
    evidence: list[EvidenceChunk] = Field(default_factory=list)


class ComparisonResponse(BaseModel):
    """Structured cross-agency comparison response."""

    question: str
    response_language: LanguageCode = "en"
    agencies: list[AgencyComparison]
