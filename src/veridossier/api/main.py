"""FastAPI application, system status, and document ingestion endpoints."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, Request, Response, status
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from veridossier.database import MongoDatabase
from veridossier.domain.comparisons import ComparisonRequest, ComparisonResponse
from veridossier.domain.documents import DocumentDetail, DocumentSummary, DocumentUploadMetadata
from veridossier.domain.evidence import EvidenceChunk
from veridossier.domain.questions import QuestionRequest, QuestionResponse
from veridossier.domain.search import SearchRequest, SearchResponse
from veridossier.evidence.validation import CitationValidator
from veridossier.generation.comparisons import ComparisonService
from veridossier.generation.questions import QuestionAnsweringService
from veridossier.generation.qwen import GenerationUnavailableError, LocalQwenGenerator
from veridossier.ingestion.pdf import PdfIngestionError
from veridossier.retrieval.service import HybridRetrievalService, RetrievalUnavailableError
from veridossier.settings import get_settings
from veridossier.storage.evidence import EvidenceNotFoundError, EvidenceStore
from veridossier.storage.documents import DocumentNotFoundError, DocumentStore, DuplicateDocumentError


class SystemStatus(BaseModel):
    """Status contract shared with the Angular frontend."""

    status: Literal["healthy", "degraded"]
    mongodb: Literal["connected", "disconnected"]
    vector_index: Literal["ready", "not_initialized"] = "not_initialized"
    local_model: Literal["loaded", "not_loaded"] = "not_loaded"
    zero_egress: bool


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Open and close the single MongoDB client used by the API."""
    settings = get_settings()
    database = MongoDatabase(settings)
    database.connect()
    app.state.database = database
    app.state.document_store = DocumentStore(database, settings)
    app.state.evidence_store = EvidenceStore(database)
    app.state.retrieval_service = HybridRetrievalService(database, settings)
    qwen_generator = LocalQwenGenerator(settings)
    app.state.question_answering_service = QuestionAnsweringService(
        retrieval_service=app.state.retrieval_service,
        generator=qwen_generator,
        citation_validator=CitationValidator(app.state.evidence_store),
        settings=settings,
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


def build_status(request: Request) -> SystemStatus:
    """Build the current system status without duplicating endpoint logic."""
    mongodb_status = request.app.state.database.status()
    retrieval_service = request.app.state.retrieval_service
    return SystemStatus(
        status="healthy" if mongodb_status == "connected" else "degraded",
        mongodb=mongodb_status,
        vector_index="ready" if retrieval_service.has_vector_index else "not_initialized",
        local_model="loaded" if retrieval_service.is_model_loaded else "not_loaded",
        zero_egress=get_settings().zero_egress,
    )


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
    language: Annotated[str, Query(min_length=2, max_length=16)] = "en",
    version_date: Annotated[date | None, Query()] = None,
    source_url: Annotated[str | None, Query(max_length=2048)] = None,
    workspace_id: Annotated[str | None, Query(min_length=1, max_length=120)] = None,
) -> DocumentSummary | JSONResponse:
    """Upload one PDF and store its page-aware passages."""
    metadata = DocumentUploadMetadata(
        agency=agency,
        language=language,
        version_date=version_date,
        original_source_url=source_url,
        workspace_id=workspace_id or get_settings().default_workspace_id,
    )
    try:
        return request.app.state.document_store.create_document(
            file_name=filename,
            pdf_bytes=await request.body(),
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
        return request.app.state.question_answering_service.answer(question_request)
    except (RetrievalUnavailableError, GenerationUnavailableError) as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@app.post("/api/comparisons", response_model=ComparisonResponse)
def compare_agencies(comparison_request: ComparisonRequest, request: Request) -> ComparisonResponse:
    """Compare agency-specific local evidence for one question."""
    try:
        return request.app.state.comparison_service.compare(comparison_request)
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
