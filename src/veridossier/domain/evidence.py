"""Evidence models used by retrieval, generation, and citation validation."""

from pydantic import BaseModel


class EvidenceChunk(BaseModel):
    """Authoritative passage text loaded from MongoDB."""

    chunk_id: str
    document_id: str
    workspace_id: str
    document_title: str
    agency: str
    language: str
    page_number: int
    passage_position: int
    passage_text: str
