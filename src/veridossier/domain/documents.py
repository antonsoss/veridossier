"""Shared document models used by the API and storage layer."""

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field


IngestionStatus = Literal["ingested", "failed"]


class DocumentUploadMetadata(BaseModel):
    """Metadata supplied by the user during PDF upload."""

    agency: str
    version_date: date | None = None
    original_source_url: str | None = None
    workspace_id: str


class PassageResponse(BaseModel):
    """A page-aware passage stored for retrieval and citation."""

    passage_id: str
    document_id: str
    workspace_id: str
    agency: str
    language: str
    page_number: int
    passage_position: int
    passage_text: str


class DocumentSummary(BaseModel):
    """Document fields needed by the Library list view."""

    document_id: str
    title: str
    agency: str
    language: str
    language_detection_method: str = "legacy_user_supplied"
    language_detection_confidence: float | None = Field(default=None, ge=0, le=1)
    version_date: date | None = None
    original_source_url: str | None = None
    local_file_path: str
    sha256_hash: str = Field(min_length=64, max_length=64)
    page_count: int
    passage_count: int
    ingestion_status: IngestionStatus
    workspace_id: str
    created_at: datetime


class DocumentDetail(DocumentSummary):
    """Document detail response with the passages used for later retrieval."""

    passages: list[PassageResponse] = Field(default_factory=list)
