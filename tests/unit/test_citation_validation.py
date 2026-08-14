"""Tests for exact citation validation."""

import pytest

from veridossier.domain.evidence import EvidenceChunk
from veridossier.domain.questions import GeneratedClaim
from veridossier.evidence.validation import CitationValidationError, CitationValidator


def test_validator_accepts_exact_quotes_from_supplied_workspace_evidence() -> None:
    chunk = _chunk()
    validator = CitationValidator(FakeEvidenceStore(chunk))

    claims = validator.validate(
        claims=[
            GeneratedClaim(
                statement="Long-term evidence supports shelf life.",
                chunk_id=chunk.chunk_id,
                quote="Long-term stability evidence",
            )
        ],
        supplied_evidence=[chunk],
        workspace_id="demo",
    )

    assert claims[0].document_title == "Stability Guidance"
    assert claims[0].page_number == 1


def test_validator_rejects_quotes_that_do_not_appear_exactly() -> None:
    chunk = _chunk()
    validator = CitationValidator(FakeEvidenceStore(chunk))

    with pytest.raises(CitationValidationError):
        validator.validate(
            claims=[
                GeneratedClaim(
                    statement="Long-term evidence supports shelf life.",
                    chunk_id=chunk.chunk_id,
                    quote="long term stability evidence",
                )
            ],
            supplied_evidence=[chunk],
            workspace_id="demo",
        )


def test_validator_accepts_pdf_line_break_equivalent_quotes() -> None:
    chunk = EvidenceChunk(
        chunk_id="chunk-001",
        document_id="doc-001",
        workspace_id="demo",
        document_title="Stability Guidance",
        agency="Health Canada",
        language="en",
        page_number=1,
        passage_position=1,
        passage_text="Long-term stability evidence\nshould support the proposed shelf life.",
    )
    validator = CitationValidator(FakeEvidenceStore(chunk))

    claims = validator.validate(
        claims=[
            GeneratedClaim(
                statement="Long-term evidence supports shelf life.",
                chunk_id=chunk.chunk_id,
                quote="Long-term stability evidence should support",
            )
        ],
        supplied_evidence=[chunk],
        workspace_id="demo",
    )

    assert claims[0].quote == "Long-term stability evidence\nshould support"


def test_validator_rejects_claims_for_unsupplied_chunks() -> None:
    chunk = _chunk()
    validator = CitationValidator(FakeEvidenceStore(chunk))

    with pytest.raises(CitationValidationError):
        validator.validate(
            claims=[
                GeneratedClaim(
                    statement="Unsupported claim.",
                    chunk_id="missing",
                    quote="Long-term stability evidence",
                )
            ],
            supplied_evidence=[chunk],
            workspace_id="demo",
        )


def _chunk() -> EvidenceChunk:
    return EvidenceChunk(
        chunk_id="chunk-001",
        document_id="doc-001",
        workspace_id="demo",
        document_title="Stability Guidance",
        agency="Health Canada",
        language="en",
        page_number=1,
        passage_position=1,
        passage_text="Long-term stability evidence should support the proposed shelf life.",
    )


class FakeEvidenceStore:
    def __init__(self, chunk: EvidenceChunk) -> None:
        self._chunk = chunk

    def get_chunk(self, *, chunk_id: str, workspace_id: str) -> EvidenceChunk:
        if chunk_id != self._chunk.chunk_id or workspace_id != self._chunk.workspace_id:
            raise ValueError("not found")
        return self._chunk
