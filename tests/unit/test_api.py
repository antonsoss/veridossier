"""Tests for the FastAPI status and document ingestion contracts."""

from datetime import UTC, date, datetime

from fastapi.testclient import TestClient

from veridossier.api.main import app
from veridossier.database import MongoDatabase
from veridossier.domain.documents import DocumentDetail, DocumentSummary, PassageResponse
from veridossier.domain.search import SearchResponse, SearchResult
from veridossier.retrieval.service import RetrievalUnavailableError
from veridossier.storage.documents import DocumentStore, DuplicateDocumentError


def _stub_database(monkeypatch, *, status: str = "connected") -> None:
    monkeypatch.setattr(MongoDatabase, "connect", lambda self: None)
    monkeypatch.setattr(MongoDatabase, "status", lambda self: status)
    monkeypatch.setattr(DocumentStore, "ensure_indexes", lambda self: None)


def _document_summary() -> DocumentSummary:
    return DocumentSummary(
        document_id="64df7f0f0f0f0f0f0f0f0f0f",
        title="Demo Guidance",
        agency="Health Canada",
        language="en",
        version_date=date(2026, 1, 15),
        original_source_url="https://example.test/demo.pdf",
        local_file_path="runtime_data/documents/demo/hash.pdf",
        sha256_hash="a" * 64,
        page_count=3,
        passage_count=6,
        ingestion_status="ingested",
        workspace_id="demo",
        created_at=datetime(2026, 1, 15, tzinfo=UTC),
    )


def test_health_reports_connected_components(monkeypatch) -> None:
    _stub_database(monkeypatch, status="connected")

    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "mongodb": "connected",
        "vector_index": "not_initialized",
        "local_model": "not_loaded",
        "zero_egress": True,
    }


def test_system_status_reports_a_disconnected_database(monkeypatch) -> None:
    _stub_database(monkeypatch, status="disconnected")

    with TestClient(app) as client:
        response = client.get("/api/system/status")

    assert response.status_code == 200
    assert response.json()["status"] == "degraded"
    assert response.json()["mongodb"] == "disconnected"


def test_create_document_passes_pdf_bytes_and_metadata_to_store(monkeypatch) -> None:
    _stub_database(monkeypatch)
    captured = {}

    class FakeDocumentStore:
        def create_document(self, *, file_name, pdf_bytes, metadata):
            captured["file_name"] = file_name
            captured["pdf_bytes"] = pdf_bytes
            captured["metadata"] = metadata
            return _document_summary()

    with TestClient(app) as client:
        client.app.state.document_store = FakeDocumentStore()
        response = client.post(
            "/api/documents",
            params={
                "filename": "demo-guidance.pdf",
                "agency": "Health Canada",
                "language": "en",
                "version_date": "2026-01-15",
                "source_url": "https://example.test/demo.pdf",
            },
            content=b"%PDF-1.7 demo",
            headers={"content-type": "application/pdf"},
        )

    assert response.status_code == 201
    assert response.json()["title"] == "Demo Guidance"
    assert captured["file_name"] == "demo-guidance.pdf"
    assert captured["pdf_bytes"] == b"%PDF-1.7 demo"
    assert captured["metadata"].agency == "Health Canada"
    assert captured["metadata"].version_date == date(2026, 1, 15)
    assert captured["metadata"].workspace_id == "demo"


def test_create_document_returns_duplicate_warning(monkeypatch) -> None:
    _stub_database(monkeypatch)

    class FakeDocumentStore:
        def create_document(self, *, file_name, pdf_bytes, metadata):
            raise DuplicateDocumentError(_document_summary())

    with TestClient(app) as client:
        client.app.state.document_store = FakeDocumentStore()
        response = client.post(
            "/api/documents",
            params={"filename": "demo-guidance.pdf", "agency": "Health Canada"},
            content=b"%PDF-1.7 demo",
        )

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "duplicate_document"
    assert response.json()["detail"]["document"]["title"] == "Demo Guidance"


def test_get_document_returns_page_aware_passages(monkeypatch) -> None:
    _stub_database(monkeypatch)
    passage = PassageResponse(
        passage_id="64df7f0f0f0f0f0f0f0f0f10",
        document_id="64df7f0f0f0f0f0f0f0f0f0f",
        workspace_id="demo",
        agency="Health Canada",
        language="en",
        page_number=2,
        passage_position=1,
        passage_text="Evidence text on the second page.",
    )

    class FakeDocumentStore:
        def get_document(self, *, document_id, workspace_id):
            return DocumentDetail(**_document_summary().model_dump(), passages=[passage])

    with TestClient(app) as client:
        client.app.state.document_store = FakeDocumentStore()
        response = client.get("/api/documents/64df7f0f0f0f0f0f0f0f0f0f")

    assert response.status_code == 200
    assert response.json()["passages"][0]["page_number"] == 2
    assert response.json()["passages"][0]["passage_position"] == 1


def test_search_retrieves_ranked_evidence_without_generation(monkeypatch) -> None:
    _stub_database(monkeypatch)
    captured = {}

    class FakeRetrievalService:
        @property
        def has_vector_index(self):
            return False

        @property
        def is_model_loaded(self):
            return False

        def search(self, request):
            captured["request"] = request
            return SearchResponse(
                workspace_id=request.workspace_id,
                query=request.query,
                results=[
                    SearchResult(
                        chunk_id="64df7f0f0f0f0f0f0f0f0f11",
                        document_id="64df7f0f0f0f0f0f0f0f0f0f",
                        document_title="Demo Guidance",
                        agency="Health Canada",
                        language="en",
                        page_number=2,
                        passage_position=1,
                        passage_text="Shelf-life evidence appears here.",
                        semantic_rank=1,
                        keyword_rank=2,
                        hybrid_rank=1,
                        hybrid_score=0.032522,
                    )
                ],
            )

    with TestClient(app) as client:
        client.app.state.retrieval_service = FakeRetrievalService()
        response = client.post(
            "/api/search",
            json={
                "workspace_id": "demo",
                "query": "What evidence supports the proposed shelf life?",
                "agency_filters": ["Health Canada"],
                "document_ids": [],
                "limit": 6,
            },
        )

    assert response.status_code == 200
    assert captured["request"].workspace_id == "demo"
    assert captured["request"].agency_filters == ["Health Canada"]
    assert response.json()["results"][0]["document_title"] == "Demo Guidance"
    assert response.json()["results"][0]["hybrid_rank"] == 1


def test_search_reports_when_local_retrieval_stack_is_unavailable(monkeypatch) -> None:
    _stub_database(monkeypatch)

    class FakeRetrievalService:
        @property
        def has_vector_index(self):
            return False

        @property
        def is_model_loaded(self):
            return False

        def search(self, request):
            raise RetrievalUnavailableError("Multilingual-E5-small is not available locally.")

    with TestClient(app) as client:
        client.app.state.retrieval_service = FakeRetrievalService()
        response = client.post(
            "/api/search",
            json={"workspace_id": "demo", "query": "shelf life", "limit": 6},
        )

    assert response.status_code == 503
    assert "Multilingual-E5-small" in response.json()["detail"]
