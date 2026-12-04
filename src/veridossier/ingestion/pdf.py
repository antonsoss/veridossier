"""PDF validation, extraction, cleaning, and page-aware passage creation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import re
import subprocess
import sys
from typing import Protocol

from veridossier.champion import embedding_revision, embedding_source
from veridossier.settings import Settings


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


class PassageTokenizer(Protocol):
    """Minimal tokenizer interface needed to create offset-preserving chunks."""

    def offset_mapping(self, text: str) -> list[tuple[int, int]]:
        """Return character offsets for non-special tokens in ``text``."""

        ...


class PassageTokenizerUnavailableError(RuntimeError):
    """Raised when the configured local passage tokenizer cannot be loaded."""


class WhitespacePassageTokenizer:
    """Small deterministic tokenizer used by pure-function tests."""

    def offset_mapping(self, text: str) -> list[tuple[int, int]]:
        return [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]


class E5PassageTokenizer:
    """Load the configured E5 tokenizer without downloading at runtime."""

    def __init__(self, model_name: str, *, local_files_only: bool = True) -> None:
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:  # pragma: no cover - depends on local environment
            raise PassageTokenizerUnavailableError(
                "transformers is not installed. Install the retrieval dependencies first."
            ) from exc

        try:
            source = embedding_source(model_name)
            tokenizer = AutoTokenizer.from_pretrained(
                source,
                revision=embedding_revision(source),
                local_files_only=local_files_only,
                use_fast=True,
            )
        except Exception as exc:  # pragma: no cover - depends on local model cache
            raise PassageTokenizerUnavailableError(
                f"The E5 tokenizer for {model_name} is not available locally. "
                "Prepare the embedding model before ingesting documents."
            ) from exc

        if not tokenizer.is_fast:
            raise PassageTokenizerUnavailableError(
                f"The tokenizer for {model_name} does not provide offset mappings."
            )
        self._tokenizer = tokenizer

    def offset_mapping(self, text: str) -> list[tuple[int, int]]:
        encoded = self._tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )
        return [
            (int(start), int(end))
            for start, end in encoded["offset_mapping"]
            if int(end) > int(start)
        ]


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


def extract_pdf(
    pdf_bytes: bytes, *, file_name: str, settings: Settings,
    on_page: Callable[[int, int, str], None] | None = None,
) -> ExtractedPdf:
    """Extract embedded text or use local OCR while preserving original page numbers."""
    with TemporaryDirectory(prefix="veridossier-ocr-") as work_dir:
        output = Path(work_dir) / "pages.json"
        command = [
            sys.executable, "-IB", str(Path(__file__).with_name("paddleocr_worker.py")),
            "--models", str(settings.ocr_model_dir.absolute()), "--output", str(output),
        ]

        def run_worker():
            return subprocess.run(
                command, input=pdf_bytes, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=settings.ocr_timeout_seconds, check=False,
            )

        try:
            if on_page is None:
                completed = run_worker()
            else:
                progress_path = Path(work_dir) / "progress.jsonl"
                command.extend(["--progress", str(progress_path)])
                with progress_path.open("w+", encoding="utf-8") as updates, ThreadPoolExecutor(max_workers=1) as pool:
                    worker = pool.submit(run_worker)
                    while True:
                        done, _ = wait([worker], timeout=0.2)
                        while True:
                            position = updates.tell()
                            line = updates.readline()
                            if not line.endswith("\n"):
                                updates.seek(position)
                                break
                            on_page(*json.loads(line))
                        if done:
                            break
                    completed = worker.result()
        except subprocess.TimeoutExpired as exc:
            raise PdfIngestionError("PaddleOCR timed out while processing the PDF.") from exc
        except OSError as exc:
            raise PdfIngestionError("The local PaddleOCR worker could not be started.") from exc

        if completed.returncode != 0:
            raise PdfIngestionError("PaddleOCR could not process the PDF. Check the local OCR setup.")
        try:
            result = json.loads(output.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise PdfIngestionError("PaddleOCR did not return a readable result.") from exc

    if "error" in result:
        raise PdfIngestionError(result["error"])

    title = _clean_title(result["title"]) or _title_from_file_name(file_name)
    pages = [ExtractedPage(index, text) for index, text in enumerate(result["pages"], start=1)]
    return ExtractedPdf(title=title, page_count=len(pages), pages=clean_repeated_page_noise(pages))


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


def create_passages(
    pages: list[ExtractedPage],
    *,
    tokenizer: PassageTokenizer,
    max_tokens: int = 300,
    overlap_tokens: int = 60,
    on_page: Callable[[int, int, int], None] | None = None,
) -> list[Passage]:
    """Create page-bounded token windows with proposal-defined overlap."""
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive.")
    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be non-negative and smaller than max_tokens.")

    passages: list[Passage] = []
    for index, page in enumerate(pages, start=1):
        page_passages = _chunk_page_text(
            page.text,
            tokenizer=tokenizer,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )
        passages.extend(
            Passage(
                page_number=page.page_number,
                passage_position=index,
                passage_text=passage_text,
            )
            for index, passage_text in enumerate(page_passages, start=1)
        )
        if on_page:
            on_page(index, len(pages), len(passages))
    return passages


def _chunk_page_text(
    text: str,
    *,
    tokenizer: PassageTokenizer,
    max_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    """Slice one page into offset-preserving token windows."""
    offsets = tokenizer.offset_mapping(text)
    if not offsets:
        return []
    if len(offsets) <= max_tokens:
        return [text.strip()]

    stride = max_tokens - overlap_tokens
    chunks: list[str] = []
    for start in range(0, len(offsets), stride):
        end = min(start + max_tokens, len(offsets))
        char_start = offsets[start][0]
        char_end = offsets[end - 1][1]
        chunk = text[char_start:char_end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(offsets):
            break
    return chunks


def _find_repeated_boundary_lines(pages: list[ExtractedPage]) -> set[str]:
    if len(pages) < 3:
        return set()

    boundary_lines: list[str] = []
    for page in pages:
        lines = [line.strip() for line in page.text.splitlines() if line.strip()]
        if not lines:
            continue
        boundary_lines.extend({lines[0], lines[-1]})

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
