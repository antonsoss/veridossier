"""Local English/French language cues shared by ingestion, answers, and evaluation."""

import re
import unicodedata
from typing import Literal

LanguageCode = Literal["en", "fr"]

ENGLISH_WORDS = frozenset(
    ["an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "for", "from", "has", "have", "if", "in", "into", "is", "it", "may", "not", "of", "should", "that", "the", "their", "these", "this", "to", "was", "were", "when", "which", "with", "you", "your"]
)
FRENCH_WORDS = frozenset(
    ["afin", "au", "aux", "avec", "ce", "ces", "cette", "dans", "de", "des", "du", "elle", "en", "est", "et", "etre", "il", "la", "le", "les", "leur", "ne", "ou", "par", "pas", "peut", "pour", "que", "qui", "sont", "sur", "un", "une", "vous", "votre"]
)

# Short questions often contain only an interrogative and a shared drug or medical term.
# Keep cognates such as "dose", "patient" and "information" neutral.
_SHORT_EN = ENGLISH_WORDS | frozenset(
    ["what", "why", "where", "who", "whom", "how", "does", "do", "did", "will", "would", "could", "must", "much", "many", "please", "yes", "no", "enough", "evidence", "insufficient", "daily", "summarize", "list"]
)
_SHORT_FR = FRENCH_WORDS | frozenset(
    ["quel", "quelle", "quels", "quelles", "qu", "comment", "pourquoi", "quand", "combien", "dont", "doit", "doivent", "peuvent", "oui", "non", "veuillez", "resumez", "indique", "indiquee", "preuves", "posologie", "quotidien", "quotidienne", "maximale", "indiquez", "faut"]
)


def normalize_language_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(char for char in decomposed if not unicodedata.combining(char))
    return re.sub(r"\s+", " ", text).strip()


def short_text_language_scores(text: str) -> tuple[int, int]:
    """Count distinct EN and FR cues, splitting elisions and hyphenated questions."""
    words = set(re.findall(r"[a-z]+", normalize_language_text(text)))
    return len(words & _SHORT_EN), len(words & _SHORT_FR)


def resolve_response_language(
    question: str, requested: LanguageCode | None = None, accept_language: str = ""
) -> LanguageCode:
    if requested is not None:
        return requested
    english, french = short_text_language_scores(question)
    if english != french:
        return "en" if english > french else "fr"

    # For ambiguous input (e.g. "Dose?"), prefer the client's highest-ranked
    # supported locale. Preserve the existing default for clients without a preference.
    best: LanguageCode = "en"
    best_quality = 0.0
    for entry in accept_language.lower().split(","):
        tag, _, parameter = entry.strip().partition(";")
        language = tag.strip().split("-")[0]
        if language not in ("en", "fr"):
            continue
        quality = 1.0
        if parameter:
            key, _, value = parameter.strip().partition("=")
            try:
                quality = float(value) if key.strip() == "q" else 0.0
            except ValueError:
                continue
        if best_quality < quality <= 1:
            best, best_quality = language, quality
    return best
