"""Lightweight regulatory-reference extraction for keyword retrieval."""

from __future__ import annotations

import re


REFERENCE_PATTERNS = [
    re.compile(r"\bICH\s+[A-Z]\d+[A-Z]?(?:\([Rr]?\d+\))?", re.IGNORECASE),
    re.compile(r"\b(?:NDS|ANDS|CTA|IND|NDA|BLA|MAA)\b"),
    re.compile(r"\b(?:GVP|GMP|GLP|GCP)\s+Module\s+[IVXLCDM]+\b", re.IGNORECASE),
    re.compile(r"\b(?:section|clause|annex)\s+\d+(?:\.\d+)*(?:\([a-z0-9]+\))?", re.IGNORECASE),
]


def extract_regulatory_references(text: str) -> list[str]:
    """Extract exact regulatory anchors that MongoDB text search should preserve."""
    references: set[str] = set()
    for pattern in REFERENCE_PATTERNS:
        for match in pattern.findall(text):
            references.add(" ".join(match.split()))
    return sorted(references, key=str.casefold)
