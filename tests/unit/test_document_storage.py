"""Tests for storing detected document language and its provenance."""

from types import SimpleNamespace

import pytest

from veridossier.domain.documents import DocumentUploadMetadata
from veridossier.ingestion.pdf import (
    ExtractedPage,
    ExtractedPdf,
    PdfIngestionError,
    WhitespacePassageTokenizer,
)
from veridossier.settings import Settings
from veridossier.storage.documents import DocumentStore


class FakeCollection:
    """Small in-memory collection surface used by document-ingestion tests."""

    def __init__(self) -> None:
        self.records: list[dict] = []

    def find_one(self, _query):
        return None

    def insert_one(self, record):
        self.records.append(record)

    def insert_many(self, records, *, ordered):
        assert ordered is True
        self.records.extend(records)


def _store(tmp_path) -> tuple[DocumentStore, SimpleNamespace]:
    collections = SimpleNamespace(
        documents=FakeCollection(),
        chunks=FakeCollection(),
        audit_events=FakeCollection(),
    )
    database = SimpleNamespace(database=collections)
    return (
        DocumentStore(
            database,
            Settings(runtime_data_dir=tmp_path),
            passage_tokenizer=WhitespacePassageTokenizer(),
        ),
        collections,
    )


def _metadata() -> DocumentUploadMetadata:
    return DocumentUploadMetadata(agency="Health Canada", workspace_id="demo")


def test_create_document_stores_detected_language_on_document_and_chunks(
    monkeypatch, tmp_path
) -> None:
    store, collections = _store(tmp_path)
    extracted = ExtractedPdf(
        title="Demo Product Monograph",
        page_count=1,
        pages=[
            ExtractedPage(
                1,
                "Product Monograph. Health Canada. The product is for patients and should be "
                "used with care when the dose is adjusted by a healthcare professional.",
            )
        ],
    )
    monkeypatch.setattr("veridossier.storage.documents.extract_pdf", lambda *_args, **_kwargs: extracted)

    document = store.create_document(
        file_name="demo.pdf",
        pdf_bytes=b"%PDF-1.7 demo",
        metadata=_metadata(),
    )

    assert document.language == "en"
    assert document.language_detection_method == "local_stopword_frequency_v1"
    assert document.language_detection_confidence is not None
    assert collections.documents.records[0]["language"] == "en"
    assert collections.chunks.records[0]["language"] == "en"
    assert collections.audit_events.records[0]["details"]["language"] == "en"


def test_create_document_rejects_textless_pdf_before_writing_or_storing(
    monkeypatch, tmp_path
) -> None:
    store, collections = _store(tmp_path)
    extracted = ExtractedPdf(
        title="Scanned Document",
        page_count=1,
        pages=[ExtractedPage(1, "")],
    )
    monkeypatch.setattr("veridossier.storage.documents.extract_pdf", lambda *_args, **_kwargs: extracted)

    with pytest.raises(PdfIngestionError, match="no extractable text"):
        store.create_document(
            file_name="scan.pdf",
            pdf_bytes=b"%PDF-1.7 scan",
            metadata=_metadata(),
        )

    assert collections.documents.records == []
    assert collections.chunks.records == []
    assert not (tmp_path / "documents").exists()


def test_legacy_document_without_detection_metadata_remains_readable(tmp_path) -> None:
    store, _collections = _store(tmp_path)
    record = {
        "_id": "legacy-id",
        "title": "Legacy Document",
        "agency": "Health Canada",
        "language": "fr",
        "local_file_path": "runtime_data/documents/demo/legacy.pdf",
        "sha256_hash": "a" * 64,
        "page_count": 1,
        "passage_count": 1,
        "ingestion_status": "ingested",
        "workspace_id": "demo",
        "created_at": "2026-01-15T00:00:00Z",
    }

    document = store._serialize_document(record)

    assert document.language_detection_method == "legacy_user_supplied"
    assert document.language_detection_confidence is None
