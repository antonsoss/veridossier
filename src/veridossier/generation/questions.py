"""Question-answering workflow with local generation and validated citations."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

from veridossier.domain.evidence import EvidenceChunk
from veridossier.domain.questions import (
    GeneratedClaim,
    GenerationTimings,
    QuestionRequest,
    QuestionResponse,
    ValidatedClaim,
)
from veridossier.domain.search import SearchRequest
from veridossier.evidence.validation import CitationValidationError, CitationValidator
from veridossier.generation.qwen import (
    GenerationUnavailableError,
    InvalidModelReply,
    LocalQwenGenerator,
)
from veridossier.language import (
    ENGLISH_WORDS,
    FRENCH_WORDS,
    LanguageCode,
    resolve_response_language,
)
from veridossier.retrieval.service import (
    HybridRetrievalService,
    RetrievalUnavailableError,
)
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

_QUESTION_STOP_WORDS = ENGLISH_WORDS | FRENCH_WORDS | frozenset(
    ["who", "what", "where", "why", "how", "does", "do", "did", "which", "quel", "quelle", "quels", "quelles", "quand", "pourquoi", "comment", "combien", "doit", "doivent", "mais"]
)
_SECTION_HEADING = re.compile(r"(?m)^[^\n:]{1,90}:[ \t]*$")
_MAX_SECTION_QUOTE = 480
_QUANTITY = re.compile(
    r"(?<!\w)(\d+(?:[.,]\d+)*)(?:\s*(%|°[CF]|(?:[mkµμun]?g|[mdcµμu]?L)\b))?",
    re.IGNORECASE,
)


def _quantities(text: str) -> set[tuple[str, str]]:
    """Collect written numbers and explicit mass, volume or temperature units."""
    quantities = set()
    for number, unit in _QUANTITY.findall(text):
        quantities.add((number, ""))
        if unit:
            quantities.add((number, unit.casefold().replace("μ", "u")))
    return quantities


@dataclass(frozen=True)
class AnswerWording:
    prompt_language: str
    citation_revision: str
    no_evidence: str
    insufficient: str
    invalid_citations: str
    invalid_reply: str
    extractive_answer: str
    extractive_claim: str


ANSWER_WORDING = {
    "en": AnswerWording(
        prompt_language="English",
        citation_revision=(
            "State the requested fact in English without restating the question. If a short phrase is enough, "
            "use it in both answer and statement. Choose a quote that proves it. For a city, for example, "
            "write the city name in answer and statement."
        ),
        no_evidence=NO_RETRIEVED_EVIDENCE_MESSAGE,
        insufficient=INSUFFICIENT_EVIDENCE_MESSAGE,
        invalid_citations=CITATION_VALIDATION_FAILED_MESSAGE,
        invalid_reply="The model did not return a complete, verifiable answer. You can review the retrieved passages below.",
        extractive_answer='The strongest retrieved evidence states: "{quote}"',
        extractive_claim="The quotation comes from the selected documents.",
    ),
    "fr": AnswerWording(
        prompt_language="French (français)",
        citation_revision=(
            "Donne le fait demandé en français, sans reformuler la question. Si un groupe de mots suffit, "
            "emploie ce groupe de mots dans answer et dans statement. Choisis une citation qui le prouve. "
            "Pour une ville, par exemple, écris le nom de la ville dans answer et statement."
        ),
        no_evidence="Je n’ai trouvé aucun passage pertinent dans les documents sélectionnés pour répondre à cette question.",
        insufficient="Les éléments de preuve validés dans les documents sélectionnés ne suffisent pas pour répondre à cette question.",
        invalid_citations="J’ai trouvé des passages pertinents, mais les citations de la réponse générée n’ont pas pu être validées.",
        invalid_reply="Le modèle n’a pas produit de réponse complète et vérifiable. Vous pouvez consulter les passages ci-dessous.",
        extractive_answer="Selon le passage le plus pertinent, « {quote} »",
        extractive_claim="La citation provient des documents sélectionnés.",
    ),
}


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
        expand_query: Callable[[str], str] | None = None,
    ) -> None:
        self._retrieval_service = retrieval_service
        self._generator = generator
        self._citation_validator = citation_validator
        self._settings = settings
        self._expand_query = expand_query

    def answer(self, request: QuestionRequest) -> QuestionResponse:
        """Retrieve evidence, run local Qwen, and return a supported answer or abstention."""
        started_at = perf_counter()
        language = resolve_response_language(request.question, request.response_language)

        history = [
            {"user": turn.question[:200], "assistant": turn.answer[:200]}
            for turn in request.history or []
        ]
        query = request.question
        if history:
            # Lead with the current question. Short excerpts keep the older subject
            # available for pronouns without filling the retrieval query with dialogue.
            recent = history[-1]
            context = [recent["user"], recent["assistant"], *(turn["user"] for turn in reversed(history[:-1]))]
            query = "\n".join([query, *context])[:2_000]
        first = self._answer_once(request, language, history, query)
        if first.status != "insufficient_evidence" or not first.evidence or self._expand_query is None:
            return first

        rewrite_start = perf_counter()
        try:
            terms = self._expand_query(query)
            rewrite_ms = self._elapsed_ms(rewrite_start)
            if not terms or terms.casefold() == query.casefold():
                first.timings_ms.generation_ms += rewrite_ms
                first.timings_ms.total_ms = self._elapsed_ms(started_at)
                return first
            retry = self._answer_once(request, language, history, terms, expanded=True)
        except (GenerationUnavailableError, RetrievalUnavailableError):
            first.timings_ms.total_ms = self._elapsed_ms(started_at)
            return first
        result = retry if retry.status == "answered" else first
        result.timings_ms = GenerationTimings(
            retrieval_ms=first.timings_ms.retrieval_ms + retry.timings_ms.retrieval_ms,
            generation_ms=first.timings_ms.generation_ms + rewrite_ms + retry.timings_ms.generation_ms,
            validation_ms=first.timings_ms.validation_ms + retry.timings_ms.validation_ms,
            total_ms=self._elapsed_ms(started_at),
        )
        return result

    def _answer_once(
        self, request: QuestionRequest, language: LanguageCode, history: list[dict[str, str]],
        query: str, *, expanded: bool = False,
    ) -> QuestionResponse:
        started_at = perf_counter()
        wording = ANSWER_WORDING[language]
        retrieval_started_at = perf_counter()
        search_response = self._retrieval_service.search(
            SearchRequest(
                workspace_id=request.workspace_id,
                query=query,
                query_language=resolve_response_language(request.question, accept_language=language),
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
                language=language,
                message=wording.no_evidence,
            )

        generation_started_at = perf_counter()
        quote_terms = f"{request.question} {query}" if expanded else request.question
        quote_options = self._build_quote_options(quote_terms, evidence)
        prompt_question = request.question
        if history:
            prompt_question = (
                "Use the conversation to resolve references in the latest question. "
                "Use only the evidence packet to support the answer. A new subject overrides earlier topics. "
                "If a reference is still ambiguous, ask what needs clarifying, with empty claims. "
                "Do not repeat the user's question.\nEarlier messages (oldest first):\n"
                + json.dumps(history, ensure_ascii=False)
                + "\nLatest question to answer:\n" + request.question
            )
        prompt_evidence = evidence
        if expanded:
            # Show exactly the passages the retry can cite. Keep full chunks for validation and the UI.
            selected = {option.chunk_id: option.quote for option in quote_options}
            prompt_evidence = [
                chunk.model_copy(update={"passage_text": selected[chunk.chunk_id]})
                for chunk in evidence if chunk.chunk_id in selected
            ]
        prompt = self._build_prompt(prompt_question, prompt_evidence, quote_options, language)
        if expanded:
            prompt += ("\nUse the quote that explicitly connects the requested entity to the requested fact. "
                       "Distinguish an individual case from a group. If no quote does so, abstain."
                       "\nKeep the answer short. When the quote is in the requested language, use its exact words "
                       "for the answer and the claim. Include only the words that answer the question.")
        try:
            generated_answer = self._generator.generate(prompt)
        except InvalidModelReply:
            return self._insufficient_response(
                evidence=evidence,
                retrieval_ms=retrieval_ms,
                generation_ms=self._elapsed_ms(generation_started_at),
                validation_ms=0,
                total_started_at=started_at,
                language=language,
                message=wording.invalid_reply,
            )
        generation_ms = self._elapsed_ms(generation_started_at)

        # A non-empty answer without claims is the model's abstention signal. Do not
        # turn it into an extractive answer: that would erase the distinction between
        # "the evidence does not answer this" and "the evidence supports this".
        if (expanded or generated_answer.answer.strip()) and not generated_answer.claims:
            reply = generated_answer.answer.strip()
            if request.history is not None and reply.endswith("?") and reply.casefold() != request.question.casefold():
                return QuestionResponse(
                    status="clarification_needed",
                    response_language=language,
                    answer=generated_answer.answer.strip(),
                    timings_ms=GenerationTimings(
                        retrieval_ms=retrieval_ms, generation_ms=generation_ms,
                        validation_ms=0, total_ms=self._elapsed_ms(started_at),
                    ),
                )
            return self._insufficient_response(
                evidence=evidence,
                retrieval_ms=retrieval_ms,
                generation_ms=generation_ms,
                validation_ms=0,
                total_started_at=started_at,
                language=language,
                message=wording.insufficient,
            )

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
            fallback_response = None if expanded else self._extractive_fallback_response(
                question=request.question,
                language=language,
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
                language=language,
                message=wording.invalid_citations,
            )

        answer_text = self._display_answer_text(generated_answer)
        supported = self._claims_have_textual_support(validated_claims, answer_text)
        validation_ms = self._elapsed_ms(validation_started_at)
        # The live pipeline can revise a paraphrase against its already verified sources.
        # Leave numerical mismatches and failed repairs to the normal search retry.
        if (
            not supported and answer_text and not expanded and self._expand_query is not None
            and self._quantities_have_support(validated_claims, answer_text)
        ):
            revision_started_at = perf_counter()
            try:
                revision = self._generator.generate(f"{prompt}\n{wording.citation_revision}")
            except GenerationUnavailableError:
                revision = None
            generation_ms += self._elapsed_ms(revision_started_at)
            if revision is not None and revision.claims:
                validation_started_at = perf_counter()
                revised_text = self._display_answer_text(revision)
                revised_claims = self._validate_revision(
                    revision.claims, revised_text, validated_claims, quote_options, evidence, request.workspace_id,
                )
                revised_statement = " ".join(dict.fromkeys(claim.statement.strip() for claim in revised_claims))
                validation_ms += self._elapsed_ms(validation_started_at)
                if revised_statement and resolve_response_language(revised_statement, accept_language=language) == language:
                    # Publish only the statements that passed the grounding check.
                    validated_claims = revised_claims
                    answer_text = revised_statement
                    supported = True
        if not supported:
            return self._insufficient_response(
                evidence=evidence,
                retrieval_ms=retrieval_ms,
                generation_ms=generation_ms,
                validation_ms=validation_ms,
                total_started_at=started_at,
                language=language,
                message=wording.invalid_citations,
            )

        if not answer_text:
            fallback_response = None if expanded else self._extractive_fallback_response(
                question=request.question,
                language=language,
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
                language=language,
                message=wording.insufficient,
            )

        return QuestionResponse(
            status="answered",
            response_language=language,
            answer=answer_text,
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
                    passage_text=result.passage_text,
                )
            )
        return evidence

    def _build_prompt(
        self,
        question: str,
        evidence: list[EvidenceChunk],
        quote_options: list[QuoteOption],
        language: LanguageCode,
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
        output_language = ANSWER_WORDING[language].prompt_language
        return (
            "/no_think\n"
            "You are VeriDossier, a local regulatory evidence assistant.\n"
            "Use only the supplied evidence packet. Do not use outside knowledge.\n"
            "Use quote_options for citations. Do not create your own citation quote.\n"
            "Return only one valid JSON object with exactly the keys answer and claims.\n"
            "Rules:\n"
            f"- Write the answer and claim statements in {output_language}.\n"
            "- Answer only what the evidence directly supports; do not guess or add outside facts.\n"
            "- If the evidence does not directly answer the question, return an empty answer and an empty claims array.\n"
            "- Every claim must cite one supplied chunk_id.\n"
            "- Every claim must use one supplied quote_id from quote_options.\n"
            "- Every quote must copy exactly one complete quote option; do not shorten, extend, or paraphrase it.\n"
            "- The claim chunk_id must match the selected quote option chunk_id.\n"
            "- Do not use placeholder text such as example answers, example IDs, or example quotes.\n"
            "- The answer value must directly answer the question; never output only Yes, No, Oui, or Non.\n"
            "- Keep the answer concise.\n\n"
            f"Question:\n{question}\n\n"
            f"Evidence packet:\n{json.dumps(packet, ensure_ascii=False)}\n\n"
            f"Quote options:\n{json.dumps(quotes, ensure_ascii=False)}\n\n"
            f"Final output-language instruction: write the answer and every claim statement in {output_language}."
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
        headings = list(_SECTION_HEADING.finditer(passage_text))
        for index, heading in enumerate(headings):
            if not question_terms.intersection(self._important_terms(heading.group())):
                continue
            end = headings[index + 1].start() if index + 1 < len(headings) else len(passage_text)
            section = passage_text[heading.start():end].strip()
            if len(section) > _MAX_SECTION_QUOTE:
                # Keep complete sentences so conditions following the heading stay in context.
                endings = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", section)
                           if m.end() <= _MAX_SECTION_QUOTE]
                if not endings:
                    continue
                section = section[:endings[-1]]
            if len(section) > len(heading.group().strip()):
                return section

        candidates = [
            candidate.strip()
            for candidate in re.split(r"(?<=[.!?;])\s+", passage_text)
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
        return {
            term
            for term in re.findall(r"[A-Za-zÀ-ÿ0-9][A-Za-zÀ-ÿ0-9'-]{2,}", question.casefold())
            if term not in _QUESTION_STOP_WORDS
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
        language: LanguageCode,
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
                        statement=ANSWER_WORDING[language].extractive_claim,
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
            response_language=language,
            answer=ANSWER_WORDING[language].extractive_answer.format(quote=quote_option.quote),
            claims=validated_claims,
            evidence=evidence,
            timings_ms=GenerationTimings(
                retrieval_ms=retrieval_ms,
                generation_ms=generation_ms,
                validation_ms=validation_ms,
                total_ms=self._elapsed_ms(total_started_at),
            ),
        )

    def _display_answer_text(self, generated_answer) -> str:
        """Replace a one-word yes/no with its grounded claim when available."""
        answer = generated_answer.answer.strip()
        if generated_answer.claims:
            without_leading_confirmation = re.sub(
                r"^(?:yes|no|oui|non)[,:]\s*",
                "",
                answer,
                count=1,
                flags=re.IGNORECASE,
            ).strip()
            if without_leading_confirmation != answer:
                return without_leading_confirmation
            if answer.casefold() in {"yes", "no", "oui", "non"}:
                return generated_answer.claims[0].statement.strip()
        return answer

    def _claims_have_textual_support(self, claims: list[ValidatedClaim], answer: str) -> bool:
        """Check the selected source quotes after citation IDs have been resolved."""
        for claim in claims:
            statement_terms = self._support_terms(claim.statement)
            passage_terms = self._support_terms(claim.quote)
            if not statement_terms:
                return False
            overlap = len(statement_terms & passage_terms) / len(statement_terms)
            if overlap < 0.45:
                return False
        return self._quantities_have_support(claims, answer)

    def _quantities_have_support(self, claims: list[ValidatedClaim], answer: str) -> bool:
        cited_quantities = set()
        for claim in claims:
            quote_quantities = _quantities(claim.quote)
            if not _quantities(claim.statement) <= quote_quantities:
                return False
            cited_quantities.update(quote_quantities)
        return _quantities(answer) <= cited_quantities

    def _validate_revision(
        self, claims: list[GeneratedClaim], answer: str, original: list[ValidatedClaim],
        options: list[QuoteOption], evidence: list[EvidenceChunk], workspace_id: str,
    ) -> list[ValidatedClaim]:
        """Accept a wording change only with the same exact sources and the usual checks."""
        if not answer:
            return []
        try:
            revised = self._citation_validator.validate(
                claims=self._claims_with_authoritative_quote_options(claims, options),
                supplied_evidence=evidence, workspace_id=workspace_id,
            )
        except CitationValidationError:
            return []
        if {(c.chunk_id, c.quote) for c in revised} != {(c.chunk_id, c.quote) for c in original}:
            return []
        if _quantities(" ".join(c.statement for c in revised)) != _quantities(" ".join(c.statement for c in original)):
            return []
        return revised if self._claims_have_textual_support(revised, answer) else []

    def _support_terms(self, text: str) -> set[str]:
        """Return simple English/French content stems for grounding checks."""
        # Compare the noun in « l'archive » with « une archive » for either apostrophe style.
        text = re.sub(r"\b(?:[cdjlmnst]|qu)['’]", "", text.casefold())
        stop_words = {
            "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
            "how", "in", "is", "it", "of", "on", "or", "that", "the", "their", "this", "to",
            "was", "were", "what", "when", "where", "which", "who", "with", "about", "also",
            "au", "aux", "avec", "ce", "cette", "dans", "de", "des", "du", "elle", "en", "est",
            "et", "le", "la", "les", "leur", "leurs", "mais", "ne", "nos", "notre", "ou", "par",
            "pas", "pour", "quelle", "quel", "quels", "qui", "s", "sa", "se", "ses", "son", "sont",
            "sur", "un", "une", "vos", "votre", "y",
        }
        terms: set[str] = set()
        for term in re.findall(r"[A-Za-zÀ-ÿ0-9][A-Za-zÀ-ÿ0-9'-]{2,}", text):
            if term in stop_words:
                continue
            stem = term
            for suffix in (
                "issement", "issements", "ation", "ations", "ement", "ements",
                "ing", "ed", "ly", "es", "s", "e",
            ):
                if len(stem) > len(suffix) + 3 and stem.endswith(suffix):
                    stem = stem[: -len(suffix)]
                    break
            terms.add(stem)
        return terms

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
        language: LanguageCode,
        message: str,
    ) -> QuestionResponse:
        return QuestionResponse(
            status="insufficient_evidence",
            response_language=language,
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
