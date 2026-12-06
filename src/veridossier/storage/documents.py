"""MongoDB document storage for page-aware PDF ingestion."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bson import ObjectId
from bson.errors import InvalidId
from pymongo import ASCENDING, DESCENDING
from pymongo.errors import DuplicateKeyError

from veridossier.database import MongoDatabase
from veridossier.domain.documents import (
    DocumentDetail,
    DocumentSummary,
    DocumentUploadMetadata,
    PassageResponse,
)
from veridossier.ingestion.language import (
    LanguageDetectionError,
    detect_document_language,
)
from veridossier.ingestion.pdf import (
    E5PassageTokenizer,
    ExtractedPdf,
    PassageTokenizer,
    PassageTokenizerUnavailableError,
    PdfIngestionError,
    calculate_sha256,
    create_passages,
    extract_pdf,
    validate_pdf_bytes,
)
from veridossier.retrieval.references import extract_regulatory_references
from veridossier.settings import Settings


class DuplicateDocumentError(ValueError):
    """Raised when a workspace already contains the uploaded PDF hash."""

    def __init__(self, document: DocumentSummary) -> None:
        super().__init__("This PDF already exists in the selected workspace.")
        self.document = document


class DocumentNotFoundError(ValueError):
    """Raised when a document cannot be found inside a workspace."""


class DocumentStore:
    """Persist document metadata, page passages, and audit events."""

    def __init__(
        self,
        database: MongoDatabase,
        settings: Settings,
        *,
        passage_tokenizer: PassageTokenizer | None = None,
        pdf_extractor: Callable[..., ExtractedPdf] | None = None,
    ) -> None:
        self._database = database
        self._settings = settings
        self._passage_tokenizer = passage_tokenizer
        self._pdf_extractor = pdf_extractor

    @property
    def _db(self):
        return self._database.database

    def ensure_indexes(self) -> None:
        """Create the document, chunk, keyword, and audit indexes required by the MVP."""
        documents = self._db.documents
        chunks = self._db.chunks
        audit_events = self._db.audit_events
        evaluation_runs = self._db.evaluation_runs

        documents.create_index(
            [("workspace_id", ASCENDING), ("sha256_hash", ASCENDING)],
            unique=True,
            name="uniq_workspace_document_hash",
        )
        documents.create_index(
            [("workspace_id", ASCENDING), ("_id", ASCENDING)],
            name="lookup_workspace_document",
        )
        documents.create_index([("workspace_id", ASCENDING), ("agency", ASCENDING)], name="by_agency")
        documents.create_index([("workspace_id", ASCENDING), ("language", ASCENDING)], name="by_language")
        documents.create_index(
            [("workspace_id", ASCENDING), ("version_date", DESCENDING)],
            name="by_version_date",
        )
        documents.create_index([("workspace_id", ASCENDING)], name="workspace_isolation")

        chunks.create_index(
            [("workspace_id", ASCENDING), ("document_id", ASCENDING), ("page_number", ASCENDING)],
            name="lookup_document_page",
        )
        chunks.create_index(
            [
                ("workspace_id", ASCENDING),
                ("document_id", ASCENDING),
                ("page_number", ASCENDING),
                ("passage_position", ASCENDING),
            ],
            unique=True,
            name="uniq_document_page_passage",
        )
        chunks.create_index([("workspace_id", ASCENDING), ("agency", ASCENDING)], name="chunks_by_agency")
        chunks.create_index([("workspace_id", ASCENDING), ("language", ASCENDING)], name="chunks_by_language")
        chunks.create_index([("workspace_id", ASCENDING)], name="chunks_workspace_isolation")
        chunks.create_index(
            [
                ("passage_text", "text"),
                ("document_title", "text"),
                ("agency", "text"),
                ("regulatory_references", "text"),
            ],
            default_language="none",
            name="chunks_keyword_text",
        )

        audit_events.create_index(
            [("workspace_id", ASCENDING), ("created_at", DESCENDING)],
            name="audit_workspace_time",
        )
        evaluation_runs.create_index(
            [("workspace_id", ASCENDING), ("created_at", DESCENDING)],
            name="evaluation_workspace_time",
        )

    def create_document(
        self,
        *,
        file_name: str,
        pdf_bytes: bytes,
        metadata: DocumentUploadMetadata,
    ) -> DocumentSummary:
        """Ingest one PDF, store its bytes locally, and persist page-aware passages."""
        max_size_bytes = self._settings.max_pdf_upload_mb * 1024 * 1024
        validate_pdf_bytes(pdf_bytes, max_size_bytes=max_size_bytes)
        document_hash = calculate_sha256(pdf_bytes)

        existing_document = self._find_by_hash(metadata.workspace_id, document_hash)
        if existing_document is not None:
            raise DuplicateDocumentError(existing_document)

        extractor = self._pdf_extractor or extract_pdf
        extracted_pdf = extractor(pdf_bytes, file_name=file_name, settings=self._settings)
        try:
            language_detection = detect_document_language(
                page.text for page in extracted_pdf.pages
            )
        except LanguageDetectionError as exc:
            raise PdfIngestionError(str(exc)) from exc

        passages = create_passages(
            extracted_pdf.pages,
            tokenizer=self._get_passage_tokenizer(),
            max_tokens=self._settings.retrieval_chunk_size_tokens,
            overlap_tokens=self._settings.retrieval_chunk_overlap_tokens,
        )
        if not passages:
            raise PdfIngestionError(
                "PaddleOCR did not find any passages in the PDF."
            )
        local_file_path = self._write_pdf(metadata.workspace_id, document_hash, pdf_bytes)
        document_id = ObjectId()
        created_at = datetime.now(UTC)

        document_record = {
            "_id": document_id,
            "title": extracted_pdf.title,
            "agency": metadata.agency,
            "language": language_detection.language,
            "language_detection_method": language_detection.method,
            "language_detection_confidence": language_detection.confidence,
            "version_date": metadata.version_date.isoformat() if metadata.version_date else None,
            "original_source_url": metadata.original_source_url,
            "local_file_path": str(local_file_path),
            "sha256_hash": document_hash,
            "page_count": extracted_pdf.page_count,
            "passage_count": len(passages),
            "ingestion_status": "ingested",
            "workspace_id": metadata.workspace_id,
            "original_file_name": file_name,
            "created_at": created_at,
        }
        chunk_records = [
            {
                "_id": ObjectId(),
                "document_id": document_id,
                "workspace_id": metadata.workspace_id,
                "agency": metadata.agency,
                "language": language_detection.language,
                "document_title": extracted_pdf.title,
                "regulatory_references": extract_regulatory_references(
                    f"{extracted_pdf.title}\n{passage.passage_text}"
                ),
                "page_number": passage.page_number,
                "passage_position": passage.passage_position,
                "passage_text": passage.passage_text,
                "created_at": created_at,
            }
            for passage in passages
        ]

        try:
            self._db.documents.insert_one(document_record)
            if chunk_records:
                self._db.chunks.insert_many(chunk_records, ordered=True)
        except DuplicateKeyError as exc:
            duplicate = self._find_by_hash(metadata.workspace_id, document_hash)
            if duplicate is not None:
                raise DuplicateDocumentError(duplicate) from exc
            raise

        self._record_audit_event(
            event_type="document_ingested",
            workspace_id=metadata.workspace_id,
            document_id=document_id,
            details={
                "sha256_hash": document_hash,
                "page_count": extracted_pdf.page_count,
                "passage_count": len(passages),
                "language": language_detection.language,
                "language_detection_method": language_detection.method,
                "language_detection_confidence": language_detection.confidence,
            },
        )
        return self._serialize_document(document_record)

    def _get_passage_tokenizer(self) -> PassageTokenizer:
        """Load the local E5 tokenizer once for proposal-defined chunking."""
        if self._passage_tokenizer is not None:
            return self._passage_tokenizer

        try:
            self._passage_tokenizer = E5PassageTokenizer(
                self._settings.embedding_model_name,
                local_files_only=not self._settings.embedding_model_auto_download,
            )
        except PassageTokenizerUnavailableError as exc:
            raise PdfIngestionError(str(exc)) from exc
        return self._passage_tokenizer

    def list_documents(self, *, workspace_id: str) -> list[DocumentSummary]:
        """Return documents for one workspace, newest first."""
        records = self._db.documents.find({"workspace_id": workspace_id}).sort("created_at", DESCENDING)
        return [self._serialize_document(record) for record in records]

    def get_document(self, *, document_id: str, workspace_id: str) -> DocumentDetail:
        """Return one document with its page-aware passages."""
        object_id = self._object_id(document_id)
        record = self._db.documents.find_one({"_id": object_id, "workspace_id": workspace_id})
        if record is None:
            raise DocumentNotFoundError("Document not found.")

        passage_records = self._db.chunks.find(
            {"document_id": object_id, "workspace_id": workspace_id}
        ).sort([("page_number", ASCENDING), ("passage_position", ASCENDING)])
        document = self._serialize_document(record)
        passages = [self._serialize_passage(passage) for passage in passage_records]
        return DocumentDetail(**document.model_dump(), passages=passages)

    def delete_document(self, *, document_id: str, workspace_id: str) -> None:
        """Delete one document, its passages, audit trail event, and local PDF."""
        object_id = self._object_id(document_id)
        record = self._db.documents.find_one({"_id": object_id, "workspace_id": workspace_id})
        if record is None:
            raise DocumentNotFoundError("Document not found.")

        self._db.chunks.delete_many({"document_id": object_id, "workspace_id": workspace_id})
        self._db.documents.delete_one({"_id": object_id, "workspace_id": workspace_id})
        self._delete_local_file(record.get("local_file_path"))
        self._record_audit_event(
            event_type="document_deleted",
            workspace_id=workspace_id,
            document_id=object_id,
            details={"sha256_hash": record.get("sha256_hash")},
        )

    def _find_by_hash(self, workspace_id: str, document_hash: str) -> DocumentSummary | None:
        record = self._db.documents.find_one({"workspace_id": workspace_id, "sha256_hash": document_hash})
        return self._serialize_document(record) if record else None

    def _write_pdf(self, workspace_id: str, document_hash: str, pdf_bytes: bytes) -> Path:
        storage_dir = self._settings.document_storage_dir / workspace_id
        storage_dir.mkdir(parents=True, exist_ok=True)
        local_file_path = storage_dir / f"{document_hash}.pdf"
        local_file_path.write_bytes(pdf_bytes)
        return local_file_path

    def _delete_local_file(self, local_file_path: Any) -> None:
        if not local_file_path:
            return

        storage_root = self._settings.document_storage_dir.resolve()
        candidate = Path(str(local_file_path)).resolve()
        if storage_root not in candidate.parents:
            return
        if candidate.exists() and candidate.is_file():
            candidate.unlink()

    def _record_audit_event(
        self,
        *,
        event_type: str,
        workspace_id: str,
        document_id: ObjectId,
        details: dict[str, Any],
    ) -> None:
        self._db.audit_events.insert_one(
            {
                "event_type": event_type,
                "workspace_id": workspace_id,
                "document_id": document_id,
                "details": details,
                "created_at": datetime.now(UTC),
            }
        )

    def _object_id(self, document_id: str) -> ObjectId:
        try:
            return ObjectId(document_id)
        except InvalidId as exc:
            raise DocumentNotFoundError("Document not found.") from exc

    def _serialize_document(self, record: dict[str, Any]) -> DocumentSummary:
        return DocumentSummary(
            document_id=str(record["_id"]),
            title=record["title"],
            agency=record["agency"],
            language=record["language"],
            language_detection_method=record.get(
                "language_detection_method", "legacy_user_supplied"
            ),
            language_detection_confidence=record.get("language_detection_confidence"),
            version_date=record.get("version_date"),
            original_source_url=record.get("original_source_url"),
            local_file_path=record["local_file_path"],
            sha256_hash=record["sha256_hash"],
            page_count=record["page_count"],
            passage_count=record.get("passage_count", 0),
            ingestion_status=record["ingestion_status"],
            workspace_id=record["workspace_id"],
            created_at=record["created_at"],
        )

    def _serialize_passage(self, record: dict[str, Any]) -> PassageResponse:
        return PassageResponse(
            passage_id=str(record["_id"]),
            document_id=str(record["document_id"]),
            workspace_id=record["workspace_id"],
            agency=record["agency"],
            language=record["language"],
            page_number=record["page_number"],
            passage_position=record["passage_position"],
            passage_text=record["passage_text"],
        )
