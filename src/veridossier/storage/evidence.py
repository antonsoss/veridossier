"""MongoDB lookups for authoritative evidence passages."""

from __future__ import annotations

from typing import Any

from bson import ObjectId
from bson.errors import InvalidId

from veridossier.database import MongoDatabase
from veridossier.domain.evidence import EvidenceChunk


class EvidenceNotFoundError(ValueError):
    """Raised when a chunk is not available inside the active workspace."""


class EvidenceStore:
    """Load page-aware passages and their document metadata from MongoDB."""

    def __init__(self, database: MongoDatabase) -> None:
        self._database = database

    @property
    def _db(self):
        return self._database.database

    def get_chunk(self, *, chunk_id: str, workspace_id: str) -> EvidenceChunk:
        """Return one authoritative chunk for citation display and validation."""
        object_id = self._object_id(chunk_id)
        chunk = self._db.chunks.find_one({"_id": object_id, "workspace_id": workspace_id})
        if chunk is None:
            raise EvidenceNotFoundError("Evidence chunk not found.")

        document = self._db.documents.find_one(
            {"_id": chunk["document_id"], "workspace_id": workspace_id},
            {"title": 1, "page_count": 1},
        )
        if document is None:
            raise EvidenceNotFoundError("Evidence document not found.")

        if chunk.get("page_number", 0) > document.get("page_count", 0):
            raise EvidenceNotFoundError("Evidence page is outside the source document.")

        return self._serialize_chunk(chunk, document)

    def _object_id(self, value: str) -> ObjectId:
        try:
            return ObjectId(value)
        except InvalidId as exc:
            raise EvidenceNotFoundError("Evidence chunk not found.") from exc

    def _serialize_chunk(self, chunk: dict[str, Any], document: dict[str, Any]) -> EvidenceChunk:
        return EvidenceChunk(
            chunk_id=str(chunk["_id"]),
            document_id=str(chunk["document_id"]),
            workspace_id=chunk["workspace_id"],
            document_title=chunk.get("document_title") or document.get("title", "Untitled document"),
            agency=chunk["agency"],
            language=chunk["language"],
            page_number=chunk["page_number"],
            passage_position=chunk["passage_position"],
            passage_text=chunk["passage_text"],
        )
