"""Tests for cross-agency comparison orchestration."""

from veridossier.domain.comparisons import ComparisonRequest
from veridossier.domain.questions import GenerationTimings, QuestionResponse
from veridossier.generation.comparisons import ComparisonService


def test_comparison_service_answers_each_agency_separately() -> None:
    question_service = FakeQuestionAnsweringService()
    service = ComparisonService(question_service)

    response = service.compare(
        ComparisonRequest(
            workspace_id="demo",
            question="Compare stability-data expectations.",
            agencies=["Health Canada", "FDA"],
            document_ids=["doc-001"],
            limit=4,
        )
    )

    assert [request.agency_filters for request in question_service.requests] == [
        ["Health Canada"],
        ["FDA"],
    ]
    assert question_service.requests[0].document_ids == ["doc-001"]
    assert question_service.requests[0].limit == 4
    assert response.question == "Compare stability-data expectations."
    assert response.agencies[0].status == "supported"
    assert response.agencies[0].finding == "Supported finding for Health Canada."
    assert response.agencies[1].status == "insufficient_evidence"
    assert response.agencies[1].finding is None


class FakeQuestionAnsweringService:
    def __init__(self) -> None:
        self.requests = []

    def answer(self, request) -> QuestionResponse:
        self.requests.append(request)
        is_supported = request.agency_filters == ["Health Canada"]
        return QuestionResponse(
            status="answered" if is_supported else "insufficient_evidence",
            answer=(
                f"Supported finding for {request.agency_filters[0]}."
                if is_supported
                else "Insufficient evidence."
            ),
            claims=[],
            evidence=[],
            timings_ms=GenerationTimings(
                retrieval_ms=1,
                generation_ms=1,
                validation_ms=1,
                total_ms=3,
            ),
        )
