"""Hybrid semantic and keyword retrieval over local regulatory passages."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

from bson import ObjectId
from bson.errors import InvalidId
from pymongo import ASCENDING
from pymongo.errors import OperationFailure

from veridossier.champion import embedding_revision, embedding_source
from veridossier.database import MongoDatabase
from veridossier.domain.search import SearchRequest, SearchResponse, SearchResult
from veridossier.language import resolve_response_language
from veridossier.retrieval.ranking import first_ranks, reciprocal_rank_fusion
from veridossier.retrieval.references import keyword_search_text
from veridossier.retrieval.reranker import BGEReranker
from veridossier.settings import Settings


class RetrievalUnavailableError(RuntimeError):
    """Raised when the local embedding or vector stack is not available."""


class E5EmbeddingModel:
    """Lazy local wrapper around the Multilingual-E5-small sentence-transformer."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model: Any | None = None

    @property
    def is_loaded(self) -> bool:
        """Return whether the embedding model has already been loaded in memory."""
        return self._model is not None

    def embed_passages(self, passages: Iterable[str]):
        """Embed passages with the E5 passage prefix."""
        return self._encode([f"passage: {passage}" for passage in passages])

    def embed_query(self, query: str):
        """Embed a query with the E5 query prefix."""
        return self._encode([f"query: {query}"])

    def prepare(self) -> None:
        """Load the model and optionally cache it for local development."""
        self._get_model(download_if_missing=self._settings.embedding_model_auto_download)

    def _encode(self, texts: list[str]):
        if not texts:
            return []

        model = self._get_model()
        try:
            return model.encode(
                texts,
                batch_size=self._settings.embedding_batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception as exc:  # pragma: no cover - depends on local model runtime
            raise RetrievalUnavailableError(f"Local embedding model could not encode text: {exc}") from exc

    def _get_model(self, *, download_if_missing: bool | None = None):
        if self._model is not None:
            return self._model

        download_if_missing = (
            self._settings.embedding_model_auto_download
            if download_if_missing is None
            else download_if_missing
        )
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - exercised in a local runtime
            raise RetrievalUnavailableError(
                "sentence-transformers is not installed. Install the retrieval dependencies first."
            ) from exc

        name = embedding_source(self._settings.embedding_model_name)
        revision = embedding_revision(name)
        should_try_local_first = self._settings.embedding_model_local_files_only or download_if_missing
        if should_try_local_first:
            try:
                self._model = SentenceTransformer(
                    name,
                    revision=revision,
                    local_files_only=True,
                )
                return self._model
            except Exception as exc:  # pragma: no cover - depends on local model cache
                if not download_if_missing:
                    raise RetrievalUnavailableError(
                        "Multilingual-E5-small is not available locally. Run "
                        "tools/prepare_embedding_model.py once while online, or set "
                        "VERIDOSSIER_EMBEDDING_MODEL_AUTO_DOWNLOAD=true for local preparation."
                    ) from exc

        try:
            self._model = SentenceTransformer(
                name,
                revision=revision,
                local_files_only=False,
            )
        except Exception as exc:  # pragma: no cover - depends on local model cache
            raise RetrievalUnavailableError(
                "Multilingual-E5-small could not be downloaded or loaded. Check that you are online "
                "for the one-time model preparation step, then restart VeriDossier."
            ) from exc

        return self._model


class WorkspaceFaissIndex:
    """Persist a rebuildable FAISS vector cache for one workspace."""

    def __init__(self, settings: Settings, embedding_model: E5EmbeddingModel) -> None:
        self._settings = settings
        self._embedding_model = embedding_model

    def has_any_index(self) -> bool:
        """Return whether at least one local FAISS file already exists."""
        return self._settings.vector_index_dir.exists() and any(
            self._settings.vector_index_dir.glob("*.faiss")
        )

    def ensure_current(self, *, workspace_id: str, chunk_records: list[dict[str, Any]]) -> dict[str, Any]:
        """Build or load the FAISS cache for the supplied workspace chunks."""
        if not chunk_records:
            return {"chunk_ids": []}

        signature = self._signature(chunk_records)
        metadata = self._read_metadata(workspace_id)
        if metadata and metadata.get("signature") == signature and self._index_path(workspace_id).exists():
            return metadata

        return self._build(workspace_id=workspace_id, chunk_records=chunk_records, signature=signature)

    def search(self, *, workspace_id: str, query: str, search_limit: int) -> list[int]:
        """Return FAISS vector positions for the query."""
        if search_limit <= 0:
            return []

        query_embedding = self._as_float32_matrix(self._embedding_model.embed_query(query))
        faiss = self._import_faiss()
        index = faiss.read_index(str(self._index_path(workspace_id)))
        _, positions = index.search(query_embedding, search_limit)
        return [int(position) for position in positions[0] if int(position) >= 0]

    def _build(
        self,
        *,
        workspace_id: str,
        chunk_records: list[dict[str, Any]],
        signature: str,
    ) -> dict[str, Any]:
        embeddings = self._as_float32_matrix(
            self._embedding_model.embed_passages(record["passage_text"] for record in chunk_records)
        )
        faiss = self._import_faiss()
        dimension = int(embeddings.shape[1])
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)

        self._settings.vector_index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self._index_path(workspace_id)))

        metadata = {
            "workspace_id": workspace_id,
            "signature": signature,
            "embedding_model": self._settings.embedding_model_name,
            "chunk_size_tokens": self._settings.retrieval_chunk_size_tokens,
            "chunk_overlap_tokens": self._settings.retrieval_chunk_overlap_tokens,
            "chunk_ids": [str(record["_id"]) for record in chunk_records],
        }
        self._metadata_path(workspace_id).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return metadata

    def _read_metadata(self, workspace_id: str) -> dict[str, Any] | None:
        path = self._metadata_path(workspace_id)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None

    def _signature(self, chunk_records: list[dict[str, Any]]) -> str:
        digest = hashlib.sha256()
        if revision := embedding_revision(self._settings.embedding_model_name):
            digest.update(f"embedding_revision={revision}\n".encode())
        digest.update(
            (
                f"embedding_model={self._settings.embedding_model_name}\n"
                f"chunk_size_tokens={self._settings.retrieval_chunk_size_tokens}\n"
                f"chunk_overlap_tokens={self._settings.retrieval_chunk_overlap_tokens}\n"
            ).encode("utf-8")
        )
        for record in chunk_records:
            created_at = record.get("created_at")
            if isinstance(created_at, datetime):
                created_value = created_at.isoformat()
            else:
                created_value = str(created_at)
            digest.update(f"{record['_id']}:{created_value}\n".encode("utf-8"))
        return digest.hexdigest()

    def _index_path(self, workspace_id: str) -> Path:
        return self._settings.vector_index_dir / f"{self._safe_workspace_id(workspace_id)}.faiss"

    def _metadata_path(self, workspace_id: str) -> Path:
        return self._settings.vector_index_dir / f"{self._safe_workspace_id(workspace_id)}.json"

    def _safe_workspace_id(self, workspace_id: str) -> str:
        cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", workspace_id).strip("._")
        return cleaned or "workspace"

    def _as_float32_matrix(self, values):
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover - exercised in a local runtime
            raise RetrievalUnavailableError("numpy is not installed. Install the retrieval dependencies first.") from exc

        array = np.asarray(values, dtype="float32")
        if array.ndim == 1:
            array = array.reshape(1, -1)
        return np.ascontiguousarray(array)

    def _import_faiss(self):
        # Import after embedding. Loading FAISS before PyTorch can crash inference on macOS.
        try:
            import faiss
        except ImportError as exc:  # pragma: no cover - exercised in a local runtime
            raise RetrievalUnavailableError("faiss-cpu is not installed. Install the retrieval dependencies first.") from exc
        return faiss


class HybridRetrievalService:
    """Retrieve local passages with E5 semantic search, MongoDB text search, and RRF."""

    def __init__(
        self,
        database: MongoDatabase,
        settings: Settings,
        *,
        embedding_model: E5EmbeddingModel | None = None,
        vector_index: WorkspaceFaissIndex | None = None,
        reranker: BGEReranker | None = None,
    ) -> None:
        self._database = database
        self._settings = settings
        self._embedding_model = embedding_model or E5EmbeddingModel(settings)
        self._vector_index = vector_index or WorkspaceFaissIndex(settings, self._embedding_model)
        self._reranker = reranker or BGEReranker(settings.reranker_model_path)

    @property
    def is_model_loaded(self) -> bool:
        """Return whether the E5 model is already resident in memory."""
        return self._embedding_model.is_loaded

    @property
    def has_vector_index(self) -> bool:
        """Return whether any FAISS vector cache exists on disk."""
        return self._vector_index.has_any_index()

    def prepare_embedding_model(self) -> None:
        """Warm or download the embedding model when local development opts in."""
        self._embedding_model.prepare()

    @property
    def _db(self):
        return self._database.database

    def search(self, request: SearchRequest) -> SearchResponse:
        """Run workspace-scoped semantic and keyword retrieval without generating an answer."""
        pool_size = self._settings.reranker_candidate_pool_size if self._settings.reranker_enabled else None
        candidates = self.rrf_candidates(request, pool_size=pool_size)
        selected = self.select_passages(request, candidates)
        return SearchResponse(workspace_id=request.workspace_id, query=request.query, results=selected)

    def select_passages(self, request: SearchRequest, candidates: list[SearchResult]) -> list[SearchResult]:
        """Select evidence from an ordered RRF pool. Tied BGE scores keep RRF order."""
        if not self._settings.reranker_enabled or not candidates:
            return candidates[:request.limit]
        try:
            scores = self._reranker.score(request.query, [hit.passage_text for hit in candidates])
            if len(scores) != len(candidates) or not all(math.isfinite(score) for score in scores):
                raise ValueError("Invalid number or value of relevance scores.")
        except Exception as exc:
            raise RetrievalUnavailableError(f"Local BGE reranking failed: {exc}") from exc
        ranked = sorted(zip(scores, candidates, strict=True), key=lambda item: -item[0])
        return [hit.model_copy(update={"reranker_score": score}) for score, hit in ranked[:request.limit]]

    def rrf_candidates(self, request: SearchRequest, *, pool_size: int | None = None) -> list[SearchResult]:
        """Fuse the scoped vector and keyword lists before selecting evidence."""
        lane_depth = max(request.limit * 4, 20, pool_size or 0)
        chunk_records = self._workspace_chunks(request.workspace_id)
        if not chunk_records:
            return []

        chunks_by_id = {str(record["_id"]): record for record in chunk_records}
        document_object_ids = self._document_object_ids(request.document_ids)
        semantic_ids = self._semantic_results(
            request=request,
            chunk_records=chunk_records,
            chunks_by_id=chunks_by_id,
            lane_depth=lane_depth,
            vector_depth=max(self._settings.semantic_candidate_pool_size, request.limit * 10, pool_size or 0),
            document_object_ids=document_object_ids,
        )
        keyword_ids = self._keyword_results(request=request, document_object_ids=document_object_ids, lane_depth=lane_depth)
        fused_scores = reciprocal_rank_fusion(
            [semantic_ids, keyword_ids],
            k=self._settings.hybrid_rrf_k,
        )
        semantic_ranks = first_ranks(semantic_ids)
        keyword_ranks = first_ranks(keyword_ids)
        document_titles = self._document_titles(chunk_records, workspace_id=request.workspace_id)

        ranked_ids = sorted(
            fused_scores,
            key=lambda chunk_id: (
                -fused_scores[chunk_id],
                semantic_ranks.get(chunk_id, 10_000),
                keyword_ranks.get(chunk_id, 10_000),
            ),
        )[:pool_size or request.limit]

        return [
            self._result(
                chunk_id=chunk_id,
                record=chunks_by_id[chunk_id],
                document_titles=document_titles,
                semantic_rank=semantic_ranks.get(chunk_id),
                keyword_rank=keyword_ranks.get(chunk_id),
                hybrid_rank=rank,
                hybrid_score=fused_scores[chunk_id],
            )
            for rank, chunk_id in enumerate(ranked_ids, start=1)
            if chunk_id in chunks_by_id
        ]

    def _workspace_chunks(self, workspace_id: str) -> list[dict[str, Any]]:
        records = self._db.chunks.find({"workspace_id": workspace_id}).sort(
            [("document_id", ASCENDING), ("page_number", ASCENDING), ("passage_position", ASCENDING)]
        )
        return list(records)

    def _semantic_results(
        self,
        *,
        request: SearchRequest,
        chunk_records: list[dict[str, Any]],
        chunks_by_id: dict[str, dict[str, Any]],
        document_object_ids: list[ObjectId],
        lane_depth: int,
        vector_depth: int,
    ) -> list[str]:
        if request.document_ids and not document_object_ids:
            return []

        metadata = self._vector_index.ensure_current(
            workspace_id=request.workspace_id,
            chunk_records=chunk_records,
        )
        chunk_ids = metadata.get("chunk_ids", [])
        if not chunk_ids:
            return []

        search_limit = len(chunk_ids) if request.agency_filters or request.document_ids else min(
            len(chunk_ids),
            vector_depth,
        )
        positions = self._vector_index.search(
            workspace_id=request.workspace_id,
            query=request.query,
            search_limit=search_limit,
        )
        ranked_chunk_ids: list[str] = []
        for position in positions:
            if position >= len(chunk_ids):
                continue
            chunk_id = chunk_ids[position]
            record = chunks_by_id.get(chunk_id)
            if record and self._matches_filters(record, request.agency_filters, document_object_ids):
                ranked_chunk_ids.append(chunk_id)
        return ranked_chunk_ids[:lane_depth]

    def _keyword_results(
        self,
        *,
        request: SearchRequest,
        document_object_ids: list[ObjectId],
        lane_depth: int,
    ) -> list[str]:
        # The text index stems each passage using its language field. Apply the
        # question's language to the search terms while searching both languages.
        text_search = {"$search": request.query}
        if self._settings.analyze_keyword_queries:
            text_search = {
                "$search": keyword_search_text(request.query),
                "$language": resolve_response_language(request.query, request.query_language),
            }
        query: dict[str, Any] = {"workspace_id": request.workspace_id, "$text": text_search}
        if request.agency_filters:
            query["agency"] = {"$in": request.agency_filters}
        if request.document_ids:
            query["document_id"] = {"$in": document_object_ids}

        projection = {"score": {"$meta": "textScore"}}
        try:
            cursor = (
                self._db.chunks.find(query, projection)
                .sort([("score", {"$meta": "textScore"})])
                .limit(lane_depth)
            )
            return [str(record["_id"]) for record in cursor]
        except OperationFailure:
            return []

    def _document_titles(
        self,
        chunk_records: list[dict[str, Any]],
        *,
        workspace_id: str,
    ) -> dict[str, str]:
        document_ids = list({record["document_id"] for record in chunk_records})
        documents = self._db.documents.find(
            {"workspace_id": workspace_id, "_id": {"$in": document_ids}},
            {"title": 1},
        )
        return {str(record["_id"]): record.get("title", "Untitled document") for record in documents}

    def _matches_filters(
        self,
        record: dict[str, Any],
        agency_filters: list[str],
        document_object_ids: list[ObjectId],
    ) -> bool:
        if agency_filters and record.get("agency") not in agency_filters:
            return False
        if document_object_ids and record.get("document_id") not in document_object_ids:
            return False
        return True

    def _document_object_ids(self, document_ids: list[str]) -> list[ObjectId]:
        object_ids: list[ObjectId] = []
        for document_id in document_ids:
            try:
                object_ids.append(ObjectId(document_id))
            except InvalidId:
                return []
        return object_ids

    def _result(
        self,
        *,
        chunk_id: str,
        record: dict[str, Any],
        document_titles: dict[str, str],
        semantic_rank: int | None,
        keyword_rank: int | None,
        hybrid_rank: int,
        hybrid_score: float,
    ) -> SearchResult:
        document_id = str(record["document_id"])
        return SearchResult(
            chunk_id=chunk_id,
            document_id=document_id,
            document_title=record.get("document_title") or document_titles.get(document_id, "Untitled document"),
            agency=record["agency"],
            language=record["language"],
            page_number=record["page_number"],
            passage_position=record["passage_position"],
            passage_text=record["passage_text"],
            semantic_rank=semantic_rank,
            keyword_rank=keyword_rank,
            hybrid_rank=hybrid_rank,
            hybrid_score=round(hybrid_score, 6),
        )
