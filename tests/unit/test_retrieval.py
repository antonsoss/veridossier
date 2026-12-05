"""Tests for hybrid retrieval helpers."""

from datetime import UTC, datetime
import sys
from types import ModuleType

from bson import ObjectId
import pytest

from veridossier.domain.search import SearchRequest
from veridossier.retrieval.ranking import first_ranks, reciprocal_rank_fusion
from veridossier.retrieval.references import extract_regulatory_references, keyword_search_text
from veridossier.retrieval.service import E5EmbeddingModel, HybridRetrievalService, RetrievalUnavailableError
from veridossier.settings import Settings


def test_reciprocal_rank_fusion_rewards_passages_seen_by_multiple_retrievers() -> None:
    scores = reciprocal_rank_fusion(
        [
            ["semantic-only", "shared"],
            ["shared", "keyword-only"],
        ],
        k=60,
    )

    assert scores["shared"] > scores["semantic-only"]
    assert scores["shared"] > scores["keyword-only"]


def test_first_ranks_uses_the_first_observed_position() -> None:
    assert first_ranks(["a", "b", "a"]) == {"a": 1, "b": 2}


@pytest.mark.parametrize(("query", "expected"), [
    ("Quand le rapport AX-23 a-t-il été publié ?", 'Quand le rapport "AX-23" a-t-il été publié ?'),
    ("Compare AX-23 and BY-18", "Compare AX-23 and BY-18"),
    ('When did "AX-23" start?', 'When did "AX-23" start?'),
    ("Check the 10-12 year follow-up", "Check the 10-12 year follow-up"),
])
def test_keyword_search_preserves_identifiers(query, expected):
    assert keyword_search_text(query) == expected


@pytest.mark.parametrize(("query", "language"), [
    ("Where are the samples stored?", "en"), ("Où sont conservés les échantillons ?", "fr"),
])
def test_keyword_search_analyzes_terms_without_filtering_documents(monkeypatch, query, language):
    db = FakeMongoDatabase([], [])
    captured = []
    def record(criteria, projection):
        captured.append(criteria)
        return FakeCursor([])
    monkeypatch.setattr(db.database.chunks, "find", record)
    service = HybridRetrievalService(db, Settings())
    service._keyword_results(request=SearchRequest(workspace_id="demo", query=query),
                             document_object_ids=[], lane_depth=20)
    assert captured == [{"workspace_id": "demo", "$text": {"$search": query, "$language": language}}]


def test_extract_regulatory_references_finds_life_sciences_anchors() -> None:
    text = "ICH Q1A(R2), CTA section 5.1, NDS, and GVP Module IX should remain searchable."

    assert extract_regulatory_references(text) == [
        "CTA",
        "GVP Module IX",
        "ICH Q1A(R2)",
        "NDS",
        "section 5.1",
    ]


def test_hybrid_retrieval_filters_by_workspace_and_returns_debug_ranks(tmp_path) -> None:
    document_id = ObjectId()
    chunk_id = ObjectId()
    other_workspace_chunk_id = ObjectId()
    created_at = datetime(2026, 8, 13, tzinfo=UTC)
    database = FakeMongoDatabase(
        documents=[
            {
                "_id": document_id,
                "workspace_id": "demo",
                "title": "Stability Guidance for Biologic Products",
            }
        ],
        chunks=[
            {
                "_id": chunk_id,
                "document_id": document_id,
                "workspace_id": "demo",
                "agency": "Health Canada",
                "language": "en",
                "document_title": "Stability Guidance for Biologic Products",
                "page_number": 1,
                "passage_position": 1,
                "passage_text": "Long-term stability evidence supports the proposed shelf life.",
                "created_at": created_at,
            },
            {
                "_id": other_workspace_chunk_id,
                "document_id": ObjectId(),
                "workspace_id": "other",
                "agency": "FDA",
                "language": "en",
                "document_title": "Out of Scope",
                "page_number": 1,
                "passage_position": 1,
                "passage_text": "This should not leak into demo workspace search.",
                "created_at": created_at,
            },
        ],
    )
    service = HybridRetrievalService(
        database,
        Settings(runtime_data_dir=tmp_path),
        embedding_model=FakeEmbeddingModel(),
        vector_index=FakeVectorIndex([0]),
    )

    response = service.search(
        SearchRequest(
            workspace_id="demo",
            query="What evidence supports the proposed shelf life?",
            agency_filters=["Health Canada"],
            document_ids=[],
            limit=5,
        )
    )

    assert len(response.results) == 1
    assert response.results[0].chunk_id == str(chunk_id)
    assert response.results[0].semantic_rank == 1
    assert response.results[0].keyword_rank == 1
    assert response.results[0].hybrid_rank == 1


def test_e5_prepare_can_download_only_when_explicitly_enabled(monkeypatch, tmp_path) -> None:
    calls: list[bool] = []

    class FakeSentenceTransformer:
        def __init__(self, model_name, *, revision, local_files_only):
            assert revision == "614241f622f53c4eeff9890bdc4f31cfecc418b3"
            calls.append(local_files_only)
            if local_files_only:
                raise OSError("model is not cached")

    fake_module = ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    monkeypatch.chdir(tmp_path)
    local_only_model = E5EmbeddingModel(Settings(_env_file=None, embedding_model_auto_download=False))
    with pytest.raises(RetrievalUnavailableError):
        local_only_model.prepare()

    dev_download_model = E5EmbeddingModel(Settings(_env_file=None, embedding_model_auto_download=True))
    dev_download_model.prepare()

    assert calls == [True, True, False]


class FakeCursor:
    def __init__(self, records):
        self._records = list(records)

    def sort(self, *args, **kwargs):
        return self

    def limit(self, limit):
        self._records = self._records[:limit]
        return self

    def __iter__(self):
        return iter(self._records)


class FakeCollection:
    def __init__(self, records):
        self._records = list(records)

    def find(self, query, projection=None):
        records = [record for record in self._records if self._matches(record, query)]
        return FakeCursor(records)

    def _matches(self, record, query):
        if record.get("workspace_id") != query.get("workspace_id"):
            return False
        if "agency" in query and record.get("agency") not in query["agency"]["$in"]:
            return False
        if "document_id" in query and record.get("document_id") not in query["document_id"]["$in"]:
            return False
        if "_id" in query and record.get("_id") not in query["_id"]["$in"]:
            return False
        return True


class FakeDb:
    def __init__(self, documents, chunks):
        self.documents = FakeCollection(documents)
        self.chunks = FakeCollection(chunks)


class FakeMongoDatabase:
    def __init__(self, documents, chunks):
        self.database = FakeDb(documents, chunks)


class FakeEmbeddingModel:
    is_loaded = True


class FakeVectorIndex:
    def __init__(self, positions):
        self._positions = positions

    def has_any_index(self):
        return True

    def ensure_current(self, *, workspace_id, chunk_records):
        return {"chunk_ids": [str(record["_id"]) for record in chunk_records]}

    def search(self, *, workspace_id, query, search_limit):
        return self._positions[:search_limit]


def test_optional_bge_reranks_scoped_candidates_before_cutoff(tmp_path):
    document, other_document = ObjectId(), ObjectId()
    records = [
        {
            "_id": ObjectId(),
            "document_id": doc,
            "workspace_id": "demo",
            "agency": "HC",
            "language": "fr",
            "page_number": i + 1,
            "passage_position": 1,
            "passage_text": str(i),
        }
        for i, doc in enumerate([document] * 51 + [other_document])
    ]
    db = FakeMongoDatabase([], records)
    index = FakeVectorIndex(list(range(len(records))))
    request = SearchRequest(workspace_id="demo", query="question", limit=5,
                            document_ids=[str(document)])

    class Scores:
        def score(self, query, passages):
            assert query == "question"
            assert passages == [str(i) for i in range(50)]
            return [float(p == "49") for p in passages]

    cfg = Settings(runtime_data_dir=tmp_path, reranker_enabled=False,
                   reranker_model_path=tmp_path / "missing")
    service = HybridRetrievalService(db, cfg, vector_index=index)
    original = service.search(request).results
    assert [hit.passage_text for hit in original] == ["0", "1", "2", "3", "4"]
    assert all(hit.reranker_score is None for hit in original)

    enabled = cfg.model_copy(update={"reranker_enabled": True})
    service = HybridRetrievalService(db, enabled, vector_index=index, reranker=Scores())
    ranked = service.search(request).results
    assert [hit.hybrid_rank for hit in ranked] == [50, 1, 2, 3, 4]
    assert [hit.reranker_score for hit in ranked] == [1, 0, 0, 0, 0]
    with pytest.raises(RetrievalUnavailableError, match="Prepare BAAI"):
        HybridRetrievalService(db, enabled, vector_index=index).search(request)
