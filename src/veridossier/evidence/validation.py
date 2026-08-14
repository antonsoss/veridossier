"""Citation validation for locally generated answers."""

from __future__ import annotations

import re

from veridossier.domain.evidence import EvidenceChunk
from veridossier.domain.questions import GeneratedClaim, ValidatedClaim
from veridossier.storage.evidence import EvidenceNotFoundError, EvidenceStore


class CitationValidationError(ValueError):
    """Raised when a generated claim cannot be tied to exact supplied evidence."""


class CitationValidator:
    """Confirm that every generated claim is backed by exact local evidence."""

    def __init__(self, evidence_store: EvidenceStore) -> None:
        self._evidence_store = evidence_store

    def validate(
        self,
        *,
        claims: list[GeneratedClaim],
        supplied_evidence: list[EvidenceChunk],
        workspace_id: str,
    ) -> list[ValidatedClaim]:
        """Validate claim chunk IDs, workspace isolation, pages, and exact quotes."""
        if not claims:
            raise CitationValidationError("The answer did not include any supported claims.")

        supplied_by_id = {chunk.chunk_id: chunk for chunk in supplied_evidence}
        validated_claims: list[ValidatedClaim] = []
        for claim in claims:
            supplied_chunk = supplied_by_id.get(claim.chunk_id)
            if supplied_chunk is None:
                raise CitationValidationError("A claim cited evidence that was not supplied to Qwen.")

            try:
                authoritative_chunk = self._evidence_store.get_chunk(
                    chunk_id=claim.chunk_id,
                    workspace_id=workspace_id,
                )
            except EvidenceNotFoundError as exc:
                raise CitationValidationError("A cited evidence chunk does not exist.") from exc

            if authoritative_chunk.workspace_id != workspace_id:
                raise CitationValidationError("A cited evidence chunk belongs to a different workspace.")
            if authoritative_chunk.page_number != supplied_chunk.page_number:
                raise CitationValidationError("A cited page does not match the supplied evidence packet.")
            validated_quote = self._exact_or_whitespace_equivalent_quote(
                quote=claim.quote,
                passage_text=authoritative_chunk.passage_text,
            )
            if validated_quote is None:
                raise CitationValidationError("A cited quote does not appear exactly in the source passage.")

            validated_claims.append(
                ValidatedClaim(
                    statement=claim.statement,
                    chunk_id=claim.chunk_id,
                    quote=validated_quote,
                    document_title=authoritative_chunk.document_title,
                    agency=authoritative_chunk.agency,
                    page_number=authoritative_chunk.page_number,
                )
            )

        return validated_claims

    def _exact_or_whitespace_equivalent_quote(self, *, quote: str, passage_text: str) -> str | None:
        """Return the exact source quote, allowing only PDF whitespace differences.

        PDF extraction can turn one visual sentence into line-broken text. The model still has
        to cite the same words in the same order; when only whitespace differs, we replace the
        model quote with the authoritative substring from MongoDB before returning it.
        """
        if quote in passage_text:
            return quote

        words = quote.split()
        if not words:
            return None

        flexible_whitespace_pattern = r"\s+".join(re.escape(word) for word in words)
        match = re.search(flexible_whitespace_pattern, passage_text)
        return match.group(0) if match else None
