"""Deterministic local English/French detection for extracted PDF text."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Literal
import re
import unicodedata


DETECTION_METHOD = "local_stopword_frequency_v1"
MAX_SAMPLE_CHARACTERS = 50_000
MIN_LANGUAGE_SCORE = 12
MIN_CONFIDENCE = 0.70

_ENGLISH_MARKERS = (
    "product monograph",
    "health canada",
    "table of contents",
    "warnings and precautions",
    "dosage and administration",
    "adverse reactions",
    "clinical pharmacology",
    "patient medication information",
)
_FRENCH_MARKERS = (
    "monographie de produit",
    "sante canada",
    "table des matieres",
    "mises en garde et precautions",
    "posologie et administration",
    "effets indesirables",
    "pharmacologie clinique",
    "renseignements sur le medicament",
)

# Function words are frequent and domain-independent, which makes them more reliable than
# medication names or scientific terms that are often identical in English and French.
_ENGLISH_WORDS = frozenset(
    {
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "for",
        "from",
        "has",
        "have",
        "if",
        "in",
        "into",
        "is",
        "it",
        "may",
        "not",
        "of",
        "should",
        "that",
        "the",
        "their",
        "these",
        "this",
        "to",
        "was",
        "were",
        "when",
        "which",
        "with",
        "you",
        "your",
    }
)
_FRENCH_WORDS = frozenset(
    {
        "afin",
        "au",
        "aux",
        "avec",
        "ce",
        "ces",
        "cette",
        "dans",
        "de",
        "des",
        "du",
        "elle",
        "en",
        "est",
        "et",
        "etre",
        "il",
        "la",
        "le",
        "les",
        "leur",
        "ne",
        "ou",
        "par",
        "pas",
        "peut",
        "pour",
        "que",
        "qui",
        "sont",
        "sur",
        "un",
        "une",
        "vous",
        "votre",
    }
)


class LanguageDetectionError(ValueError):
    """Raised when extracted text cannot be classified safely as English or French."""


@dataclass(frozen=True)
class LanguageDetection:
    """One local language classification with an auditable confidence value."""

    language: Literal["en", "fr"]
    confidence: float
    method: str = DETECTION_METHOD


def detect_document_language(page_texts: Iterable[str]) -> LanguageDetection:
    """Detect English or French from a bounded sample of extracted page text."""
    sample = _bounded_sample(page_texts)
    if not sample:
        raise LanguageDetectionError(
            "The PDF has no extractable text, so its language could not be detected. "
            "Scanned PDFs require OCR and are not supported yet."
        )

    normalized = _normalize_for_detection(sample)
    token_counts = Counter(re.findall(r"[a-z]+", normalized))
    english_score = _language_score(
        normalized,
        token_counts,
        markers=_ENGLISH_MARKERS,
        words=_ENGLISH_WORDS,
    )
    french_score = _language_score(
        normalized,
        token_counts,
        markers=_FRENCH_MARKERS,
        words=_FRENCH_WORDS,
    )
    combined_score = english_score + french_score

    if combined_score < MIN_LANGUAGE_SCORE:
        raise LanguageDetectionError(
            "The PDF does not contain enough English or French text to detect its language reliably."
        )

    winning_score = max(english_score, french_score)
    confidence = winning_score / combined_score
    if confidence < MIN_CONFIDENCE:
        raise LanguageDetectionError(
            "The PDF language is ambiguous. VeriDossier could not classify it reliably as English "
            "or French."
        )

    return LanguageDetection(
        language="en" if english_score > french_score else "fr",
        confidence=round(confidence, 4),
    )


def _bounded_sample(page_texts: Iterable[str]) -> str:
    parts: list[str] = []
    remaining = MAX_SAMPLE_CHARACTERS
    for page_text in page_texts:
        text = page_text.strip()
        if not text:
            continue
        parts.append(text[:remaining])
        remaining -= len(parts[-1])
        if remaining <= 0:
            break
    return "\n".join(parts)


def _normalize_for_detection(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    without_accents = "".join(character for character in decomposed if not unicodedata.combining(character))
    return re.sub(r"\s+", " ", without_accents).strip()


def _language_score(
    normalized_text: str,
    token_counts: Counter[str],
    *,
    markers: tuple[str, ...],
    words: frozenset[str],
) -> int:
    marker_score = sum(15 * normalized_text.count(marker) for marker in markers)
    word_score = sum(token_counts[word] for word in words)
    return marker_score + word_score
