"""FastAPI application, system status, and document ingestion endpoints."""

from asyncio import Lock
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pymongo.errors import PyMongoError
from starlette.types import Scope

from veridossier.database import MongoDatabase
from veridossier.domain.comparisons import ComparisonRequest, ComparisonResponse
from veridossier.domain.documents import (
    DocumentDetail,
    DocumentSummary,
    DocumentUploadMetadata,
)
from veridossier.domain.evidence import EvidenceChunk
from veridossier.domain.questions import QuestionRequest, QuestionResponse
from veridossier.domain.search import SearchRequest, SearchResponse
from veridossier.evidence.validation import CitationValidator
from veridossier.generation.comparisons import ComparisonService
from veridossier.generation.questions import QuestionAnsweringService
from veridossier.generation.qwen import GenerationUnavailableError, LocalQwenGenerator
from veridossier.ingestion.pdf import PdfIngestionError
from veridossier.language import resolve_response_language
from veridossier.retrieval.service import (
    HybridRetrievalService,
    RetrievalUnavailableError,
)
from veridossier.security.zero_egress import (
    build_zero_egress_status,
    install_loopback_socket_guard,
    is_loopback_request,
    runtime_downloads_disabled,
    security_headers,
)
from veridossier.settings import get_settings
from veridossier.storage.documents import (
    DocumentNotFoundError,
    DocumentStore,
    DuplicateDocumentError,
)
from veridossier.storage.evidence import EvidenceNotFoundError, EvidenceStore


class SystemStatus(BaseModel):
    """Status contract shared with the Angular frontend."""

    status: Literal["healthy", "degraded"]
    mongodb: Literal["connected", "disconnected"]
    vector_index: Literal["ready", "not_initialized"] = "not_initialized"
    local_model: Literal["loaded", "not_loaded"] = "not_loaded"
    zero_egress: bool
    privacy_status: Literal["verified", "attention_needed"]
    loopback_only: bool
    mongodb_loopback: bool
    runtime_downloads_disabled: bool
    query_retention: Literal["disabled", "enabled"]
    assets_local: bool
    allowed_runtime_connections: list[str]
    embedding_model: str
    retrieval_chunk_size_tokens: int
    retrieval_chunk_overlap_tokens: int
    ranking_method: Literal["rrf", "rrf+bge"]
    reranking_candidates: int | None
    answer_passage_limit: int
    generation_model: str
    llama_command_available: bool
    model_checksums_recorded: bool
    model_checksums: dict[str, str | None]
    document_hashes_recorded: bool


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Open and close the single MongoDB client used by the API."""
    settings = get_settings()
    if settings.zero_egress and settings.enforce_loopback_only and runtime_downloads_disabled(settings):
        install_loopback_socket_guard()
    database = MongoDatabase(settings)
    database.connect()
    app.state.database = database
    app.state.document_store = DocumentStore(database, settings)
    app.state.document_upload_lock = Lock()
    app.state.evidence_store = EvidenceStore(database)
    app.state.retrieval_service = HybridRetrievalService(database, settings)
    qwen_generator = LocalQwenGenerator(settings)
    app.state.question_answering_service = QuestionAnsweringService(
        retrieval_service=app.state.retrieval_service,
        generator=qwen_generator,
        citation_validator=CitationValidator(app.state.evidence_store),
        settings=settings,
        expand_query=qwen_generator.search_terms,
    )
    app.state.comparison_service = ComparisonService(app.state.question_answering_service)
    if settings.embedding_model_auto_download:
        app.state.retrieval_service.prepare_embedding_model()
    if settings.generation_model_auto_download:
        qwen_generator.prepare()
    if database.status() == "connected":
        app.state.document_store.ensure_indexes()
    yield
    database.close()


app = FastAPI(title="VeriDossier API", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def enforce_local_runtime(request: Request, call_next):
    """Allow only loopback requests and attach browser security headers."""
    settings = get_settings()
    headers = security_headers()
    if settings.enforce_loopback_only and not is_loopback_request(request):
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            content={"detail": "VeriDossier only accepts loopback requests in local-runtime mode."},
            headers=headers,
        )

    response = await call_next(request)
    for header, value in headers.items():
        if header not in response.headers:
            response.headers[header] = value
    return response


def build_status(request: Request) -> SystemStatus:
    """Build the current system status without duplicating endpoint logic."""
    settings = get_settings()
    mongodb_status = request.app.state.database.status()
    retrieval_service = request.app.state.retrieval_service
    document_hashes_recorded = _document_hashes_are_recorded(
        request=request,
        workspace_id=settings.default_workspace_id,
    )
    return SystemStatus(
        status="healthy" if mongodb_status == "connected" else "degraded",
        mongodb=mongodb_status,
        vector_index="ready" if retrieval_service.has_vector_index else "not_initialized",
        local_model="loaded" if retrieval_service.is_model_loaded else "not_loaded",
        retrieval_chunk_size_tokens=settings.retrieval_chunk_size_tokens,
        retrieval_chunk_overlap_tokens=settings.retrieval_chunk_overlap_tokens,
        ranking_method="rrf+bge" if settings.reranker_enabled else "rrf",
        reranking_candidates=settings.reranker_candidate_pool_size if settings.reranker_enabled else None,
        answer_passage_limit=settings.generation_max_evidence_passages,
        zero_egress=settings.zero_egress,
        **build_zero_egress_status(
            settings=settings,
            mongodb_status=mongodb_status,
            document_hashes_recorded=document_hashes_recorded,
        ),
    )


def _document_hashes_are_recorded(*, request: Request, workspace_id: str) -> bool:
    """Confirm every stored document for the workspace has a SHA-256 hash."""
    try:
        documents = request.app.state.database.database.documents
        missing_hash_count = documents.count_documents(
            {
                "workspace_id": workspace_id,
                "$or": [
                    {"sha256_hash": {"$exists": False}},
                    {"sha256_hash": None},
                    {"sha256_hash": ""},
                ],
            }
        )
    except (AttributeError, RuntimeError, PyMongoError):
        return False
    return missing_hash_count == 0


@app.get("/api/health", response_model=SystemStatus)
def health(request: Request) -> SystemStatus:
    """Report whether the API and its required database are ready."""
    return build_status(request)


@app.get("/api/system/status", response_model=SystemStatus)
def system_status(request: Request) -> SystemStatus:
    """Report the MVP components displayed by the frontend."""
    return build_status(request)


@app.post(
    "/api/documents",
    response_model=DocumentSummary,
    status_code=status.HTTP_201_CREATED,
)
async def create_document(
    request: Request,
    filename: Annotated[str, Query(min_length=1, max_length=255)],
    agency: Annotated[str, Query(min_length=1, max_length=120)],
    version_date: Annotated[date | None, Query()] = None,
    source_url: Annotated[str | None, Query(max_length=2048)] = None,
    workspace_id: Annotated[str | None, Query(min_length=1, max_length=120)] = None,
) -> DocumentSummary | JSONResponse:
    """Upload one PDF and store its page-aware passages."""
    metadata = DocumentUploadMetadata(
        agency=agency,
        version_date=version_date,
        original_source_url=source_url,
        workspace_id=workspace_id or get_settings().default_workspace_id,
    )
    pdf_bytes = await request.body()
    try:
        async with request.app.state.document_upload_lock:
            return await run_in_threadpool(
                request.app.state.document_store.create_document,
                file_name=filename,
                pdf_bytes=pdf_bytes,
                metadata=metadata,
            )
    except DuplicateDocumentError as exc:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={
                "detail": {
                    "code": "duplicate_document",
                    "message": str(exc),
                    "document": jsonable_encoder(exc.document),
                }
            },
        )
    except PdfIngestionError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@app.get("/api/documents", response_model=list[DocumentSummary])
def list_documents(
    request: Request,
    workspace_id: Annotated[str | None, Query(min_length=1, max_length=120)] = None,
) -> list[DocumentSummary]:
    """List documents uploaded to one workspace."""
    return request.app.state.document_store.list_documents(
        workspace_id=workspace_id or get_settings().default_workspace_id
    )


@app.get("/api/documents/{document_id}", response_model=DocumentDetail)
def get_document(
    document_id: str,
    request: Request,
    workspace_id: Annotated[str | None, Query(min_length=1, max_length=120)] = None,
) -> DocumentDetail:
    """Return one document and its page-aware passages."""
    try:
        return request.app.state.document_store.get_document(
            document_id=document_id,
            workspace_id=workspace_id or get_settings().default_workspace_id,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@app.delete("/api/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    document_id: str,
    request: Request,
    workspace_id: Annotated[str | None, Query(min_length=1, max_length=120)] = None,
) -> Response:
    """Delete one document and its stored passages."""
    try:
        request.app.state.document_store.delete_document(
            document_id=document_id,
            workspace_id=workspace_id or get_settings().default_workspace_id,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.post("/api/search", response_model=SearchResponse)
def search_evidence(search_request: SearchRequest, request: Request) -> SearchResponse:
    """Retrieve ranked passages without invoking a local answer-generation model."""
    try:
        return request.app.state.retrieval_service.search(search_request)
    except RetrievalUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@app.post("/api/questions", response_model=QuestionResponse)
def answer_question(question_request: QuestionRequest, request: Request) -> QuestionResponse:
    """Generate a locally supported answer with validated citations."""
    try:
        fallback_language = (
            question_request.history[-1].response_language
            if question_request.history else request.headers.get("accept-language", "")
        )
        language = resolve_response_language(question_request.question, question_request.response_language, fallback_language)
        response = request.app.state.question_answering_service.answer(
            question_request.model_copy(update={"response_language": language})
        )
        if question_request.history and response.status == "insufficient_evidence":
            follow_up = (
                "Which source or detail would you like me to check?"
                if language == "en" else "Quelle source ou quel détail voulez-vous que je vérifie ?"
            )
            response.answer += f"\n\n{follow_up}"
        return response
    except (RetrievalUnavailableError, GenerationUnavailableError) as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@app.post("/api/comparisons", response_model=ComparisonResponse)
def compare_agencies(comparison_request: ComparisonRequest, request: Request) -> ComparisonResponse:
    """Compare agency-specific local evidence for one question."""
    try:
        language = resolve_response_language(
            comparison_request.question, comparison_request.response_language, request.headers.get("accept-language", "")
        )
        return request.app.state.comparison_service.compare(
            comparison_request.model_copy(update={"response_language": language})
        )
    except (RetrievalUnavailableError, GenerationUnavailableError) as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@app.get("/api/evidence/{chunk_id}", response_model=EvidenceChunk)
def get_evidence(
    chunk_id: str,
    request: Request,
    workspace_id: Annotated[str | None, Query(min_length=1, max_length=120)] = None,
) -> EvidenceChunk:
    """Return one authoritative passage by chunk identifier."""
    try:
        return request.app.state.evidence_store.get_chunk(
            chunk_id=chunk_id,
            workspace_id=workspace_id or get_settings().default_workspace_id,
        )
    except EvidenceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


class AngularStaticFiles(StaticFiles):
    """Serve the app shell for Angular pages opened directly or refreshed."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        if path in {".", "index.html", "library", "ask", "compare", "about"}:
            response = await super().get_response("index.html", scope)
            response.headers["Cache-Control"] = "no-cache"
            return response
        return await super().get_response(path, scope)


frontend_dist_dir = get_settings().frontend_dist_dir
if frontend_dist_dir.exists():
    app.mount("/", AngularStaticFiles(directory=frontend_dist_dir, html=True), name="frontend")
