"""PDF validation, extraction, cleaning, and page-aware passage creation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re


class PdfIngestionError(ValueError):
    """Raised when an uploaded PDF cannot be ingested."""


@dataclass(frozen=True)
class ExtractedPage:
    """Text extracted from a single PDF page."""

    page_number: int
    text: str


@dataclass(frozen=True)
class ExtractedPdf:
    """Page text and metadata extracted from the PDF file."""

    title: str
    page_count: int
    pages: list[ExtractedPage]


@dataclass(frozen=True)
class Passage:
    """A page-aware passage ready to store in MongoDB."""

    page_number: int
    passage_position: int
    passage_text: str


def validate_pdf_bytes(pdf_bytes: bytes, *, max_size_bytes: int) -> None:
    """Validate that the upload is a PDF within the configured MVP size limit."""
    if not pdf_bytes:
        raise PdfIngestionError("The uploaded PDF is empty.")
    if len(pdf_bytes) > max_size_bytes:
        raise PdfIngestionError("The uploaded PDF is larger than the configured limit.")
    if not pdf_bytes.startswith(b"%PDF-"):
        raise PdfIngestionError("Only PDF files can be ingested.")


def calculate_sha256(pdf_bytes: bytes) -> str:
    """Return the stable content hash used for duplicate detection."""
    return sha256(pdf_bytes).hexdigest()


def extract_pdf(pdf_bytes: bytes, *, file_name: str) -> ExtractedPdf:
    """Extract title metadata and text by page from a PDF."""
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
    except ImportError as exc:
        raise PdfIngestionError("Install pypdf to ingest PDF documents.") from exc

    try:
        reader = PdfReader(BytesIO(pdf_bytes))
        if reader.is_encrypted:
            reader.decrypt("")
        raw_metadata_title = getattr(reader.metadata, "title", None) if reader.metadata else None
        title = _clean_title(raw_metadata_title) or _title_from_file_name(file_name)
        pages = [
            ExtractedPage(page_number=index, text=page.extract_text() or "")
            for index, page in enumerate(reader.pages, start=1)
        ]
    except (PdfReadError, OSError, ValueError) as exc:
        raise PdfIngestionError("The uploaded PDF could not be read.") from exc

    cleaned_pages = clean_repeated_page_noise(pages)
    return ExtractedPdf(title=title, page_count=len(pages), pages=cleaned_pages)


def clean_repeated_page_noise(pages: list[ExtractedPage]) -> list[ExtractedPage]:
    """Remove repeated headers or footers and normalize whitespace by page."""
    normalized_pages = [
        ExtractedPage(page_number=page.page_number, text=_normalize_page_text(page.text)) for page in pages
    ]
    repeated_lines = _find_repeated_boundary_lines(normalized_pages)
    if not repeated_lines:
        return normalized_pages

    cleaned_pages: list[ExtractedPage] = []
    for page in normalized_pages:
        lines = [line for line in page.text.splitlines() if line.strip() not in repeated_lines]
        cleaned_pages.append(
            ExtractedPage(page_number=page.page_number, text=_normalize_page_text("\n".join(lines)))
        )
    return cleaned_pages


def create_passages(pages: list[ExtractedPage], *, max_chars: int = 900) -> list[Passage]:
    """Split page text into retrieval-sized passages without crossing page boundaries."""
    # The MVP uses a simple character limit so passages stay small enough for precise retrieval
    # while preserving enough surrounding context for later page-level citations.
    passages: list[Passage] = []
    for page in pages:
        page_passages = _chunk_page_text(page.text, max_chars=max_chars)
        passages.extend(
            Passage(
                page_number=page.page_number,
                passage_position=index,
                passage_text=passage_text,
            )
            for index, passage_text in enumerate(page_passages, start=1)
        )
    return passages


def _chunk_page_text(text: str, *, max_chars: int) -> list[str]:
    paragraphs = [paragraph.strip() for paragraph in text.split("\n\n") if paragraph.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        pieces = _split_long_text(paragraph, max_chars=max_chars)
        for piece in pieces:
            candidate = f"{current}\n\n{piece}".strip() if current else piece
            if len(candidate) <= max_chars:
                current = candidate
                continue
            if current:
                chunks.append(current)
            current = piece

    if current:
        chunks.append(current)

    return chunks


def _split_long_text(text: str, *, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        if not sentence:
            continue
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            pieces.append(current)
        current = sentence

    if current:
        pieces.append(current)

    return [
        hard_piece
        for piece in pieces
        for hard_piece in (piece[i : i + max_chars].strip() for i in range(0, len(piece), max_chars))
        if hard_piece
    ]


def _find_repeated_boundary_lines(pages: list[ExtractedPage]) -> set[str]:
    if len(pages) < 3:
        return set()

    boundary_lines: list[str] = []
    for page in pages:
        lines = [line.strip() for line in page.text.splitlines() if line.strip()]
        if not lines:
            continue
        boundary_lines.extend([lines[0], lines[-1]])

    threshold = max(2, len(pages) // 2)
    return {
        line
        for line, count in Counter(boundary_lines).items()
        if count >= threshold and 3 <= len(line) <= 140
    }


def _normalize_page_text(text: str) -> str:
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]

    compact_lines: list[str] = []
    previous_was_blank = False
    for line in lines:
        if not line:
            if not previous_was_blank:
                compact_lines.append("")
            previous_was_blank = True
            continue
        compact_lines.append(line)
        previous_was_blank = False

    return "\n".join(compact_lines).strip()


def _title_from_file_name(file_name: str) -> str:
    stem = Path(file_name).stem or "Untitled document"
    return stem.replace("_", " ").replace("-", " ").strip().title()


def _clean_title(title: str | None) -> str | None:
    if not title:
        return None
    normalized = re.sub(r"\s+", " ", title).strip()
    return normalized or None
