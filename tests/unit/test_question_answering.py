"""Tests for the local question-answering workflow."""

import pytest

from veridossier.domain.evidence import EvidenceChunk
from veridossier.domain.questions import GeneratedClaim, QuestionRequest, ValidatedClaim
from veridossier.domain.search import SearchResponse, SearchResult
from veridossier.evidence.validation import CitationValidationError
from veridossier.generation.questions import NO_RETRIEVED_EVIDENCE_MESSAGE, QuestionAnsweringService
from veridossier.generation.qwen import GeneratedAnswer
from veridossier.language import resolve_response_language
from veridossier.settings import Settings


def test_question_answering_explains_when_no_evidence_is_retrieved() -> None:
    service = QuestionAnsweringService(
        retrieval_service=FakeRetrievalService(results=[]),
        generator=FakeGenerator(),
        citation_validator=FakeCitationValidator(),
        settings=Settings(),
    )

    response = service.answer(QuestionRequest(workspace_id="demo", question="What is supported?"))

    assert response.status == "insufficient_evidence"
    assert response.answer == NO_RETRIEVED_EVIDENCE_MESSAGE
    assert response.evidence == []


@pytest.mark.parametrize(("question", "requested", "browser", "expected"), [
    ("Dose?", None, "fr-CA, en;q=0.8", "fr"),
    ("Dose?", None, "fr;q=0.5, en-CA;q=0.9", "en"),
    ("Dosage?", None, "fr-CA", "fr"),
    ("Patient?", None, "de, fr;q=bad, en;q=0, fr-CA;q=0.7", "fr"),
    ("What dose?", None, "fr-CA", "en"),
    ("Quelle dose ?", None, "en-CA", "fr"),
    ("Quelle dose ?", "en", "fr-CA", "en"),
    ("What dose?", "fr", "en-CA", "fr"),
])
def test_language_precedence(question, requested, browser, expected):
    assert resolve_response_language(question, requested, browser) == expected


@pytest.mark.parametrize(("question", "language", "prompt_language"), [
    ("What is the maximum daily dose for this patient in Québec?", "en", "English"),
    ("What is the exact genetic cause of the patient’s allergy?", "en", "English"),
    ("Quelle est la dose maximale pour ce patient ?", "fr", "French (français)"),
    ("Qu'indique le document sur la posologie ?", "fr", "French (français)"),
])
def test_prompt_and_model_abstention_follow_question_language(question, language, prompt_language):
    generator = FakeGenerator(answer=GeneratedAnswer(answer="No evidence.", claims=[]))
    service = QuestionAnsweringService(
        retrieval_service=FakeRetrievalService(results=[_search_result()]),
        generator=generator, citation_validator=FakeCitationValidator(), settings=Settings(),
    )
    response = service.answer(QuestionRequest(workspace_id="demo", question=question))
    assert f"every claim statement in {prompt_language}." in generator.prompt
    assert response.status == "insufficient_evidence"
    assert response.response_language == language
    assert response.answer.startswith("Les éléments" if language == "fr" else "I do not have")


@pytest.mark.parametrize(("language", "message"), [
    ("en", "I could not retrieve"), ("fr", "Je n’ai trouvé"),
])
def test_ambiguous_question_without_evidence_honours_preference(language, message):
    service = QuestionAnsweringService(
        retrieval_service=FakeRetrievalService(results=[]), generator=FakeGenerator(),
        citation_validator=FakeCitationValidator(), settings=Settings(),
    )
    response = service.answer(QuestionRequest(workspace_id="demo", question="Dose?", response_language=language))
    assert response.status == "insufficient_evidence"
    assert response.response_language == language
    assert response.answer.startswith(message)


@pytest.mark.parametrize(("language", "refusal", "quote_intro", "statement_intro"), [
    ("en", "I retrieved local evidence", "The strongest retrieved evidence", "The quotation"),
    ("fr", "J’ai trouvé des passages", "Selon le passage", "La citation"),
])
def test_citation_failure_and_extractive_fallback_honour_preference(language, refusal, quote_intro, statement_intro):
    result = _search_result()
    generator = FakeGenerator(answer=GeneratedAnswer(
        answer="A claim.", claims=[GeneratedClaim(statement="A claim.", chunk_id=result.chunk_id, quote="invalid")],
    ))
    request = QuestionRequest(workspace_id="demo", question="What is supported?", response_language=language)
    for fail_after in (1, 2):
        service = QuestionAnsweringService(
            retrieval_service=FakeRetrievalService(results=[result]), generator=generator,
            citation_validator=FakeCitationValidator(should_fail=True, fail_after=fail_after), settings=Settings(),
        )
        response = service.answer(request)
        if fail_after == 1:
            assert response.status == "answered"
            assert response.answer.startswith(quote_intro)
            assert response.claims[0].statement.startswith(statement_intro)
            assert response.claims[0].quote == result.passage_text
            assert result.passage_text in response.answer
        else:
            assert response.status == "insufficient_evidence"
            assert response.answer.startswith(refusal)


def test_question_answering_falls_back_to_an_exact_quote_when_validation_fails() -> None:
    service = QuestionAnsweringService(
        retrieval_service=FakeRetrievalService(results=[_search_result()]),
        generator=FakeGenerator(
            answer=GeneratedAnswer(
                answer="The proposed shelf life is supported.",
                claims=[
                    GeneratedClaim(
                        statement="The proposed shelf life is supported.",
                        chunk_id="chunk-001",
                        quote="unsupported paraphrase",
                    )
                ],
            )
        ),
        citation_validator=FakeCitationValidator(should_fail=True),
        settings=Settings(),
    )

    response = service.answer(QuestionRequest(workspace_id="demo", question="What is supported?"))

    assert response.status == "answered"
    assert response.answer == (
        'The strongest retrieved evidence states: "Long-term stability evidence should support the '
        'proposed shelf life."'
    )
    assert response.claims[0].quote == "Long-term stability evidence should support the proposed shelf life."
    assert response.evidence[0].chunk_id == "chunk-001"


def test_question_answering_still_abstains_when_fallback_quote_cannot_validate() -> None:
    service = QuestionAnsweringService(
        retrieval_service=FakeRetrievalService(results=[_search_result()]),
        generator=FakeGenerator(
            answer=GeneratedAnswer(
                answer="The proposed shelf life is supported.",
                claims=[
                    GeneratedClaim(
                        statement="The proposed shelf life is supported.",
                        chunk_id="chunk-001",
                        quote="unsupported paraphrase",
                    )
                ],
            )
        ),
        citation_validator=FakeCitationValidator(should_fail=True, fail_after=2),
        settings=Settings(),
    )

    response = service.answer(QuestionRequest(workspace_id="demo", question="What is supported?"))

    assert response.status == "insufficient_evidence"


def test_question_answering_abstains_when_fallback_quote_does_not_match_question() -> None:
    service = QuestionAnsweringService(
        retrieval_service=FakeRetrievalService(results=[_search_result()]),
        generator=FakeGenerator(
            answer=GeneratedAnswer(
                answer="The approved dose is supported.",
                claims=[
                    GeneratedClaim(
                        statement="The approved dose is supported.",
                        chunk_id="chunk-001",
                        quote="unsupported paraphrase",
                    )
                ],
            )
        ),
        citation_validator=FakeCitationValidator(should_fail=True),
        settings=Settings(),
    )

    response = service.answer(
        QuestionRequest(workspace_id="demo", question="What is the approved dose for Nebulorin?")
    )

    assert response.status == "insufficient_evidence"


def test_question_answering_falls_back_when_model_returns_empty_answer() -> None:
    service = QuestionAnsweringService(
        retrieval_service=FakeRetrievalService(results=[_search_result()]),
        generator=FakeGenerator(answer=GeneratedAnswer(answer="", claims=[])),
        citation_validator=FakeCitationValidator(),
        settings=Settings(),
    )

    response = service.answer(QuestionRequest(workspace_id="demo", question="What is supported?"))

    assert response.status == "answered"
    assert response.claims[0].quote == "Long-term stability evidence should support the proposed shelf life."


@pytest.mark.parametrize(("question", "passage", "language"), [
    ("What colour is used for the boxes?", "The report is for the inspectors.", "en"),
    ("Quelle couleur est utilisée pour les boîtes ?", "Le rapport est pour les inspecteurs.", "fr"),
])
def test_fallback_abstains_when_only_function_words_match(question, passage, language):
    result = _search_result().model_copy(update={"passage_text": passage, "language": language})
    service = QuestionAnsweringService(
        retrieval_service=FakeRetrievalService(results=[result]),
        generator=FakeGenerator(answer=GeneratedAnswer(answer="", claims=[])),
        citation_validator=FakeCitationValidator(),
        settings=Settings(),
    )

    response = service.answer(QuestionRequest(workspace_id="demo", question=question))
    assert response.response_language == language
    assert response.status == "insufficient_evidence"
    assert response.claims == []


def test_question_answering_preserves_nonempty_model_abstention() -> None:
    service = QuestionAnsweringService(
        retrieval_service=FakeRetrievalService(results=[_search_result()]),
        generator=FakeGenerator(
            answer=GeneratedAnswer(
                answer="The supplied evidence does not answer this question.",
                claims=[],
            )
        ),
        citation_validator=FakeCitationValidator(),
        settings=Settings(),
    )

    response = service.answer(QuestionRequest(workspace_id="demo", question="What is supported?"))

    assert response.status == "insufficient_evidence"
    assert response.claims == []


def test_question_answering_replaces_one_word_answer_with_grounded_claim() -> None:
    service = QuestionAnsweringService(
        retrieval_service=FakeRetrievalService(results=[_search_result()]),
        generator=FakeGenerator(
            answer=GeneratedAnswer(
                answer="Yes",
                claims=[
                    GeneratedClaim(
                        statement="Long-term evidence supports shelf life.",
                        chunk_id="chunk-001",
                        quote="Long-term stability evidence should support the proposed shelf life.",
                    )
                ],
            )
        ),
        citation_validator=FakeCitationValidator(),
        settings=Settings(),
    )

    response = service.answer(QuestionRequest(workspace_id="demo", question="What is supported?"))

    assert response.status == "answered"
    assert response.answer == "Long-term evidence supports shelf life."


def test_question_answering_maps_quote_ids_to_exact_quote_options() -> None:
    citation_validator = FakeCitationValidator()
    service = QuestionAnsweringService(
        retrieval_service=FakeRetrievalService(results=[_search_result()]),
        generator=FakeGenerator(
            answer=GeneratedAnswer(
                answer="The proposed shelf life is supported.",
                claims=[
                    GeneratedClaim(
                        statement="The proposed shelf life is supported.",
                        chunk_id="chunk-001",
                        quote_id="quote-001",
                        quote="model did not copy the quote exactly",
                    )
                ],
            )
        ),
        citation_validator=citation_validator,
        settings=Settings(),
    )

    response = service.answer(QuestionRequest(workspace_id="demo", question="What is supported?"))

    assert response.status == "answered"
    assert citation_validator.claims[0].quote == (
        "Long-term stability evidence should support the proposed shelf life."
    )


def test_question_answering_prompt_includes_quote_options() -> None:
    generator = FakeGenerator()
    service = QuestionAnsweringService(
        retrieval_service=FakeRetrievalService(results=[_search_result()]),
        generator=generator,
        citation_validator=FakeCitationValidator(),
        settings=Settings(),
    )

    service.answer(QuestionRequest(workspace_id="demo", question="What is supported?"))

    assert '"quote_id": "quote-001"' in generator.prompt
    assert "Use quote_options for citations." in generator.prompt


def test_question_answering_preserves_full_retrieved_passage() -> None:
    long_passage = "Evidence " * 400
    result = _search_result().model_copy(update={"passage_text": long_passage})
    service = QuestionAnsweringService(
        retrieval_service=FakeRetrievalService(results=[result]),
        generator=FakeGenerator(),
        citation_validator=FakeCitationValidator(),
        settings=Settings(),
    )

    evidence = service._bounded_evidence([result], workspace_id="demo")

    assert evidence[0].passage_text == long_passage


class FakeRetrievalService:
    def __init__(self, *, results: list[SearchResult]) -> None:
        self._results = results

    def search(self, request) -> SearchResponse:
        return SearchResponse(workspace_id=request.workspace_id, query=request.query, results=self._results)


class FakeGenerator:
    def __init__(self, *, answer: GeneratedAnswer | None = None) -> None:
        self._answer = answer or GeneratedAnswer(answer="", claims=[])
        self.prompt = ""

    def generate(self, prompt: str) -> GeneratedAnswer:
        self.prompt = prompt
        return self._answer


class FakeCitationValidator:
    def __init__(self, *, should_fail: bool = False, fail_after: int = 1) -> None:
        self._should_fail = should_fail
        self._fail_after = fail_after
        self._calls = 0
        self.claims = []

    def validate(self, *, claims, supplied_evidence, workspace_id):
        self._calls += 1
        self.claims = claims
        if self._should_fail and self._calls <= self._fail_after:
            raise CitationValidationError("A cited quote does not appear exactly in the source passage.")
        first_evidence = supplied_evidence[0]
        return [
            ValidatedClaim(
                statement=claim.statement,
                chunk_id=claim.chunk_id,
                quote_id=claim.quote_id,
                quote=claim.quote,
                document_title=first_evidence.document_title,
                agency=first_evidence.agency,
                page_number=first_evidence.page_number,
            )
            for claim in claims
        ]


def _search_result() -> SearchResult:
    chunk = _chunk()
    return SearchResult(
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        document_title=chunk.document_title,
        agency=chunk.agency,
        language=chunk.language,
        page_number=chunk.page_number,
        passage_position=chunk.passage_position,
        passage_text=chunk.passage_text,
        semantic_rank=1,
        keyword_rank=None,
        hybrid_rank=1,
        hybrid_score=0.1,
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
