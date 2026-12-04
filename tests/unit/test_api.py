"""Tests for the FastAPI status and document ingestion contracts."""

from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from veridossier.api.main import AngularStaticFiles, app
from veridossier.database import MongoDatabase
from veridossier.domain.comparisons import AgencyComparison, ComparisonResponse
from veridossier.domain.documents import DocumentDetail, DocumentSummary, PassageResponse
from veridossier.domain.evidence import EvidenceChunk
from veridossier.domain.questions import GenerationTimings, QuestionResponse
from veridossier.domain.search import SearchResponse, SearchResult
from veridossier.retrieval.service import HybridRetrievalService, RetrievalUnavailableError
from veridossier.settings import Settings
from veridossier.storage.evidence import EvidenceNotFoundError
from veridossier.storage.documents import DocumentStore, DuplicateDocumentError


def test_angular_deep_links_and_static_assets(tmp_path: Path) -> None:
    shell = "<html><app-root></app-root></html>"
    (tmp_path / "index.html").write_text(shell)
    (tmp_path / "app.css").write_text("body { margin: 0 }")
    server = FastAPI()
    server.mount("/", AngularStaticFiles(directory=tmp_path, html=True))
    client = TestClient(server)

    for path in ("/", "/library", "/library/", "/ask?q=test", "/compare", "/about"):
        response = client.get(path)
        assert response.status_code == 200
        assert response.text == shell
        assert response.headers["content-type"].startswith("text/html")
        assert response.headers["cache-control"] == "no-cache"
    head = client.head("/library")
    assert head.status_code == 200 and head.content == b""
    assert client.get("/app.css").headers["content-type"].startswith("text/css")
    assert client.get("/api/missing").status_code == 404
    assert client.get("/brand/missing.svg").status_code == 404
    assert client.post("/library").status_code == 405


def _stub_database(monkeypatch, *, status: str = "connected") -> None:
    monkeypatch.setattr(MongoDatabase, "connect", lambda self: None)
    monkeypatch.setattr(MongoDatabase, "status", lambda self: status)
    monkeypatch.setattr(DocumentStore, "ensure_indexes", lambda self: None)
    monkeypatch.setattr(HybridRetrievalService, "has_vector_index", property(lambda self: False))
    monkeypatch.setattr(HybridRetrievalService, "is_model_loaded", property(lambda self: False))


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
    # Keep the status contract test independent of local notebook tuning in .env.
    settings = Settings(_env_file=None)
    monkeypatch.setattr("veridossier.api.main.get_settings", lambda: settings)

    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["mongodb"] == "connected"
    assert body["vector_index"] == "not_initialized"
    assert body["local_model"] == "not_loaded"
    assert body["zero_egress"] is True
    assert body["loopback_only"] is True
    assert body["runtime_downloads_disabled"] is True
    assert body["query_retention"] == "disabled"
    assert body["embedding_model"] == "intfloat/multilingual-e5-small"
    assert body["generation_model"] == "ggml-org/Qwen3-1.7B-GGUF:Q4_K_M"
    assert body["retrieval_chunk_size_tokens"] == 300
    assert body["retrieval_chunk_overlap_tokens"] == 60
    assert body["ranking_method"] == "rrf"
    assert body["reranking_candidates"] is None
    assert body["answer_passage_limit"] == 5
    assert "Content-Security-Policy" in response.headers


def test_local_runtime_rejects_non_loopback_hosts(monkeypatch) -> None:
    _stub_database(monkeypatch, status="connected")

    with TestClient(app) as client:
        response = client.get("/api/health", headers={"host": "example.com"})

    assert response.status_code == 403
    assert "loopback" in response.json()["detail"]


def test_system_status_reports_a_disconnected_database(monkeypatch) -> None:
    _stub_database(monkeypatch, status="disconnected")
    settings = Settings(_env_file=None, reranker_enabled=True)
    monkeypatch.setattr("veridossier.api.main.get_settings", lambda: settings)

    with TestClient(app) as client:
        response = client.get("/api/system/status")

    assert response.status_code == 200
    assert response.json()["status"] == "degraded"
    assert response.json()["mongodb"] == "disconnected"
    assert response.json()["ranking_method"] == "rrf+bge"
    assert response.json()["reranking_candidates"] == 50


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
    assert not hasattr(captured["metadata"], "language")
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
                "limit": 5,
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
            json={"workspace_id": "demo", "query": "shelf life", "limit": 5},
        )

    assert response.status_code == 503
    assert "Multilingual-E5-small" in response.json()["detail"]


def test_answer_question_returns_validated_local_answer(monkeypatch) -> None:
    _stub_database(monkeypatch)
    captured = {}

    class FakeQuestionAnsweringService:
        def answer(self, request):
            captured["request"] = request
            return QuestionResponse(
                status="answered",
                answer="Long-term stability evidence supports the proposed shelf life.",
                claims=[
                    {
                        "statement": "Long-term stability evidence supports shelf life.",
                        "chunk_id": "64df7f0f0f0f0f0f0f0f0f11",
                        "quote": "Long-term stability evidence",
                        "document_title": "Stability Guidance",
                        "agency": "Health Canada",
                        "page_number": 1,
                    }
                ],
                evidence=[],
                timings_ms=GenerationTimings(
                    retrieval_ms=10,
                    generation_ms=100,
                    validation_ms=2,
                    total_ms=112,
                ),
            )

    with TestClient(app) as client:
        client.app.state.question_answering_service = FakeQuestionAnsweringService()
        response = client.post(
            "/api/questions",
            headers={"Accept-Language": "fr-CA"},
            json={
                "workspace_id": "demo",
                "question": "What evidence supports the proposed shelf life?",
                "agency_filters": ["Health Canada"],
                "document_ids": [],
                "limit": 5,
            },
        )

    assert response.status_code == 200
    assert captured["request"].question == "What evidence supports the proposed shelf life?"
    assert captured["request"].response_language == "en"
    assert response.json()["status"] == "answered"
    assert response.json()["claims"][0]["page_number"] == 1


@pytest.mark.parametrize(("browser", "expected", "start"), [
    ("fr-CA,en;q=0.8", "fr", "Je n’ai trouvé"),
    ("en-CA,fr;q=0.8", "en", "I could not retrieve"),
])
def test_ask_and_compare_localize_an_ambiguous_question(monkeypatch, browser, expected, start):
    _stub_database(monkeypatch)
    monkeypatch.setattr(
        HybridRetrievalService, "search",
        lambda self, request: SearchResponse(workspace_id=request.workspace_id, query=request.query, results=[]),
    )
    headers = {"Accept-Language": browser}
    body = {"workspace_id": "demo", "question": "Dose?"}
    with TestClient(app) as client:
        ask = client.post("/api/questions", headers=headers, json=body)
        compare = client.post("/api/comparisons", headers=headers, json={**body, "agencies": ["Health Canada"]})

    assert ask.status_code == compare.status_code == 200
    assert ask.json()["response_language"] == compare.json()["response_language"] == expected
    assert ask.json()["status"] == "insufficient_evidence"
    assert ask.json()["answer"].startswith(start)
    assert compare.json()["agencies"][0]["abstention_reason"] == ask.json()["answer"]


def test_compare_agencies_returns_one_row_per_requested_agency(monkeypatch) -> None:
    _stub_database(monkeypatch)
    captured = {}

    class FakeComparisonService:
        def compare(self, request):
            captured["request"] = request
            return ComparisonResponse(
                question=request.question,
                agencies=[
                    AgencyComparison(
                        agency="Health Canada",
                        finding="Health Canada evidence supports the finding.",
                        status="supported",
                        citations=[
                            {
                                "statement": "Health Canada supports the finding.",
                                "chunk_id": "chunk-health-canada",
                                "quote": "Health Canada evidence",
                                "document_title": "Health Canada Guidance",
                                "agency": "Health Canada",
                                "page_number": 1,
                            }
                        ],
                        evidence=[],
                    ),
                    AgencyComparison(
                        agency="EMA",
                        finding=None,
                        status="insufficient_evidence",
                        citations=[],
                        evidence=[],
                    ),
                ],
            )

    with TestClient(app) as client:
        client.app.state.comparison_service = FakeComparisonService()
        response = client.post(
            "/api/comparisons",
            json={
                "workspace_id": "demo",
                "question": "Compare stability-data expectations.",
                "agencies": ["Health Canada", "EMA"],
                "document_ids": [],
                "limit": 5,
            },
        )

    assert response.status_code == 200
    assert captured["request"].agencies == ["Health Canada", "EMA"]
    assert response.json()["agencies"][0]["status"] == "supported"
    assert response.json()["agencies"][0]["citations"][0]["page_number"] == 1
    assert response.json()["agencies"][1]["status"] == "insufficient_evidence"
    assert response.json()["agencies"][1]["finding"] is None


def test_get_evidence_returns_authoritative_chunk(monkeypatch) -> None:
    _stub_database(monkeypatch)

    class FakeEvidenceStore:
        def get_chunk(self, *, chunk_id, workspace_id):
            return EvidenceChunk(
                chunk_id=chunk_id,
                document_id="64df7f0f0f0f0f0f0f0f0f0f",
                workspace_id=workspace_id,
                document_title="Stability Guidance",
                agency="Health Canada",
                language="en",
                page_number=1,
                passage_position=1,
                passage_text="Long-term stability evidence should support the proposed shelf life.",
            )

    with TestClient(app) as client:
        client.app.state.evidence_store = FakeEvidenceStore()
        response = client.get("/api/evidence/64df7f0f0f0f0f0f0f0f0f11")

    assert response.status_code == 200
    assert response.json()["chunk_id"] == "64df7f0f0f0f0f0f0f0f0f11"
    assert response.json()["document_title"] == "Stability Guidance"


def test_get_evidence_404s_for_missing_chunks(monkeypatch) -> None:
    _stub_database(monkeypatch)

    class FakeEvidenceStore:
        def get_chunk(self, *, chunk_id, workspace_id):
            raise EvidenceNotFoundError("Evidence chunk not found.")

    with TestClient(app) as client:
        client.app.state.evidence_store = FakeEvidenceStore()
        response = client.get("/api/evidence/missing")

    assert response.status_code == 404
