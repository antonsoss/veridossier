"""Question-answering workflow with local generation and validated citations."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from time import perf_counter

from veridossier.domain.evidence import EvidenceChunk
from veridossier.domain.questions import GeneratedClaim, GenerationTimings, QuestionRequest, QuestionResponse
from veridossier.domain.search import SearchRequest
from veridossier.evidence.validation import CitationValidationError, CitationValidator
from veridossier.generation.qwen import LocalQwenGenerator
from veridossier.retrieval.service import HybridRetrievalService
from veridossier.settings import Settings


INSUFFICIENT_EVIDENCE_MESSAGE = (
    "I do not have enough validated evidence in the selected documents to answer this question."
)
NO_RETRIEVED_EVIDENCE_MESSAGE = (
    "I could not retrieve matching local evidence from the selected documents for this question."
)
CITATION_VALIDATION_FAILED_MESSAGE = (
    "I retrieved local evidence, but the generated answer did not pass citation validation."
)


@dataclass(frozen=True)
class QuoteOption:
    """Exact local quote candidate supplied to the model for citation selection."""

    quote_id: str
    chunk_id: str
    quote: str


class QuestionAnsweringService:
    """Generate concise local answers only when citations validate exactly."""

    def __init__(
        self,
        *,
        retrieval_service: HybridRetrievalService,
        generator: LocalQwenGenerator,
        citation_validator: CitationValidator,
        settings: Settings,
    ) -> None:
        self._retrieval_service = retrieval_service
        self._generator = generator
        self._citation_validator = citation_validator
        self._settings = settings

    def answer(self, request: QuestionRequest) -> QuestionResponse:
        """Retrieve evidence, run local Qwen, and return a supported answer or abstention."""
        started_at = perf_counter()

        retrieval_started_at = perf_counter()
        search_response = self._retrieval_service.search(
            SearchRequest(
                workspace_id=request.workspace_id,
                query=request.question,
                agency_filters=request.agency_filters,
                document_ids=request.document_ids,
                limit=min(request.limit, self._settings.generation_max_evidence_passages),
            )
        )
        retrieval_ms = self._elapsed_ms(retrieval_started_at)
        evidence = self._bounded_evidence(search_response.results, workspace_id=request.workspace_id)
        if not evidence:
            return self._insufficient_response(
                evidence=[],
                retrieval_ms=retrieval_ms,
                generation_ms=0,
                validation_ms=0,
                total_started_at=started_at,
                message=NO_RETRIEVED_EVIDENCE_MESSAGE,
            )

        generation_started_at = perf_counter()
        quote_options = self._build_quote_options(request.question, evidence)
        generated_answer = self._generator.generate(
            self._build_prompt(request.question, evidence, quote_options)
        )
        generation_ms = self._elapsed_ms(generation_started_at)

        validation_started_at = perf_counter()
        try:
            validated_claims = self._citation_validator.validate(
                claims=self._claims_with_authoritative_quote_options(
                    generated_answer.claims,
                    quote_options,
                ),
                supplied_evidence=evidence,
                workspace_id=request.workspace_id,
            )
        except CitationValidationError:
            validation_ms = self._elapsed_ms(validation_started_at)
            fallback_response = self._extractive_fallback_response(
                question=request.question,
                evidence=evidence,
                quote_options=quote_options,
                retrieval_ms=retrieval_ms,
                generation_ms=generation_ms,
                validation_ms=validation_ms,
                total_started_at=started_at,
                workspace_id=request.workspace_id,
            )
            if fallback_response is not None:
                return fallback_response

            return self._insufficient_response(
                evidence=evidence,
                retrieval_ms=retrieval_ms,
                generation_ms=generation_ms,
                validation_ms=validation_ms,
                total_started_at=started_at,
                message=CITATION_VALIDATION_FAILED_MESSAGE,
            )

        validation_ms = self._elapsed_ms(validation_started_at)
        if not generated_answer.answer.strip():
            fallback_response = self._extractive_fallback_response(
                question=request.question,
                evidence=evidence,
                quote_options=quote_options,
                retrieval_ms=retrieval_ms,
                generation_ms=generation_ms,
                validation_ms=validation_ms,
                total_started_at=started_at,
                workspace_id=request.workspace_id,
            )
            if fallback_response is not None:
                return fallback_response

            return self._insufficient_response(
                evidence=evidence,
                retrieval_ms=retrieval_ms,
                generation_ms=generation_ms,
                validation_ms=validation_ms,
                total_started_at=started_at,
                message=INSUFFICIENT_EVIDENCE_MESSAGE,
            )

        return QuestionResponse(
            status="answered",
            answer=generated_answer.answer,
            claims=validated_claims,
            evidence=evidence,
            timings_ms=GenerationTimings(
                retrieval_ms=retrieval_ms,
                generation_ms=generation_ms,
                validation_ms=validation_ms,
                total_ms=self._elapsed_ms(started_at),
            ),
        )

    def _bounded_evidence(self, search_results, *, workspace_id: str) -> list[EvidenceChunk]:
        evidence: list[EvidenceChunk] = []
        for result in search_results[: self._settings.generation_max_evidence_passages]:
            passage_text = result.passage_text[: self._settings.generation_max_passage_chars]
            evidence.append(
                EvidenceChunk(
                    chunk_id=result.chunk_id,
                    document_id=result.document_id,
                    workspace_id=workspace_id,
                    document_title=result.document_title,
                    agency=result.agency,
                    language=result.language,
                    page_number=result.page_number,
                    passage_position=result.passage_position,
                    passage_text=passage_text,
                )
            )
        return evidence

    def _build_prompt(
        self,
        question: str,
        evidence: list[EvidenceChunk],
        quote_options: list[QuoteOption],
    ) -> str:
        packet = [
            {
                "chunk_id": chunk.chunk_id,
                "document_title": chunk.document_title,
                "agency": chunk.agency,
                "page_number": chunk.page_number,
                "passage_text": chunk.passage_text,
            }
            for chunk in evidence
        ]
        quotes = [
            {
                "quote_id": quote_option.quote_id,
                "chunk_id": quote_option.chunk_id,
                "quote": quote_option.quote,
            }
            for quote_option in quote_options
        ]
        return (
            "/no_think\n"
            "You are VeriDossier, a local regulatory evidence assistant.\n"
            "Use only the supplied evidence packet. Do not use outside knowledge.\n"
            "Use quote_options for citations. Do not create your own citation quote.\n"
            "Return only valid JSON in exactly this shape:\n"
            '{"answer":"Concise supported answer.","claims":[{"statement":"One supported claim.",'
            '"chunk_id":"chunk id from evidence","quote_id":"quote id from quote_options",'
            '"quote":"exact quote from quote_options"}]}\n'
            "Rules:\n"
            "- Every claim must cite one supplied chunk_id.\n"
            "- Every claim must use one supplied quote_id from quote_options.\n"
            "- Every quote must be copied exactly from quote_options.\n"
            "- The claim chunk_id must match the selected quote option chunk_id.\n"
            "- If the evidence is insufficient, return {\"answer\":\"\",\"claims\":[]}.\n"
            "- Keep the answer concise.\n\n"
            f"Question:\n{question}\n\n"
            f"Evidence packet:\n{json.dumps(packet, ensure_ascii=False)}\n\n"
            f"Quote options:\n{json.dumps(quotes, ensure_ascii=False)}"
        )

    def _build_quote_options(
        self,
        question: str,
        evidence: list[EvidenceChunk],
    ) -> list[QuoteOption]:
        """Create short exact quote options so Qwen can select, not recreate, citations."""
        question_terms = self._important_terms(question)
        options: list[QuoteOption] = []
        for chunk in evidence:
            quote = self._best_quote_for_chunk(chunk.passage_text, question_terms)
            if quote:
                options.append(
                    QuoteOption(
                        quote_id=f"quote-{len(options) + 1:03d}",
                        chunk_id=chunk.chunk_id,
                        quote=quote,
                    )
                )
        return options

    def _best_quote_for_chunk(self, passage_text: str, question_terms: set[str]) -> str:
        """Pick a compact citation candidate from one passage."""
        candidates = [
            candidate.strip()
            for candidate in re.split(r"(?<=[.!?])\s+", passage_text)
            if candidate.strip()
        ]
        if not candidates:
            candidates = [passage_text.strip()]

        def score(candidate: str) -> tuple[int, int]:
            normalized = candidate.casefold()
            overlap = sum(1 for term in question_terms if term in normalized)
            preferred_length = min(len(candidate), 360)
            return overlap, preferred_length

        best_candidate = max(candidates, key=score)
        if len(best_candidate) <= 420:
            return best_candidate

        return best_candidate[:420].rsplit(" ", 1)[0].strip()

    def _important_terms(self, question: str) -> set[str]:
        """Return simple lexical hints for selecting readable quote options."""
        stop_words = {"the", "and", "for", "with", "who", "what", "when", "where", "why", "how", "is", "are"}
        return {
            term
            for term in re.findall(r"[A-Za-zÀ-ÿ0-9][A-Za-zÀ-ÿ0-9'-]{2,}", question.casefold())
            if term not in stop_words
        }

    def _claims_with_authoritative_quote_options(
        self,
        claims,
        quote_options: list[QuoteOption],
    ):
        """Replace selected quote IDs with exact local quote text before validation."""
        options_by_id = {option.quote_id: option for option in quote_options}
        normalized_claims = []
        for claim in claims:
            if claim.quote_id:
                quote_option = options_by_id.get(claim.quote_id)
                if quote_option is not None:
                    normalized_claims.append(
                        claim.model_copy(
                            update={
                                "chunk_id": quote_option.chunk_id,
                                "quote": quote_option.quote,
                            }
                        )
                    )
                    continue
            normalized_claims.append(claim)
        return normalized_claims

    def _extractive_fallback_response(
        self,
        *,
        question: str,
        evidence: list[EvidenceChunk],
        quote_options: list[QuoteOption],
        retrieval_ms: int,
        generation_ms: int,
        validation_ms: int,
        total_started_at: float,
        workspace_id: str,
    ) -> QuestionResponse | None:
        """Return a conservative answer from an exact retrieved quote when generation is invalid."""
        if not quote_options:
            return None

        quote_option = quote_options[0]
        if not self._quote_supports_question(question, quote_option.quote):
            return None

        try:
            validated_claims = self._citation_validator.validate(
                claims=[
                    GeneratedClaim(
                        statement=self._extractive_claim_statement(question),
                        chunk_id=quote_option.chunk_id,
                        quote_id=quote_option.quote_id,
                        quote=quote_option.quote,
                    )
                ],
                supplied_evidence=evidence,
                workspace_id=workspace_id,
            )
        except CitationValidationError:
            return None

        return QuestionResponse(
            status="answered",
            answer=f'The strongest retrieved evidence states: "{quote_option.quote}"',
            claims=validated_claims,
            evidence=evidence,
            timings_ms=GenerationTimings(
                retrieval_ms=retrieval_ms,
                generation_ms=generation_ms,
                validation_ms=validation_ms,
                total_ms=self._elapsed_ms(total_started_at),
            ),
        )

    def _extractive_claim_statement(self, question: str) -> str:
        """Create a neutral claim statement for deterministic fallback answers."""
        return f"The retrieved evidence directly supports the question: {question}"

    def _quote_supports_question(self, question: str, quote: str) -> bool:
        """Require simple term overlap before falling back to a retrieved quote."""
        question_terms = self._stemmed_terms(question)
        quote_terms = self._stemmed_terms(quote)
        required_overlap = 1 if len(question_terms) <= 2 else 2
        return len(question_terms & quote_terms) >= required_overlap

    def _stemmed_terms(self, text: str) -> set[str]:
        """Return lightweight stems for local fallback gating without extra dependencies."""
        stems: set[str] = set()
        for term in self._important_terms(text):
            stem = term
            for suffix in ("ing", "ed", "es", "s"):
                if len(stem) > len(suffix) + 3 and stem.endswith(suffix):
                    stem = stem[: -len(suffix)]
                    break
            stems.add(stem)
        return stems

    def _insufficient_response(
        self,
        *,
        evidence: list[EvidenceChunk],
        retrieval_ms: int,
        generation_ms: int,
        validation_ms: int,
        total_started_at: float,
        message: str = INSUFFICIENT_EVIDENCE_MESSAGE,
    ) -> QuestionResponse:
        return QuestionResponse(
            status="insufficient_evidence",
            answer=message,
            claims=[],
            evidence=evidence,
            timings_ms=GenerationTimings(
                retrieval_ms=retrieval_ms,
                generation_ms=generation_ms,
                validation_ms=validation_ms,
                total_ms=self._elapsed_ms(total_started_at),
            ),
        )

    def _elapsed_ms(self, started_at: float) -> int:
        return round((perf_counter() - started_at) * 1_000)
