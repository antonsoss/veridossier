"""Cross-agency comparison workflow built on the local question-answering service."""

from veridossier.domain.comparisons import AgencyComparison, ComparisonRequest, ComparisonResponse
from veridossier.domain.questions import QuestionRequest
from veridossier.generation.questions import QuestionAnsweringService


class ComparisonService:
    """Retrieve and answer the same question separately for each agency."""

    def __init__(self, question_answering_service: QuestionAnsweringService) -> None:
        self._question_answering_service = question_answering_service

    def compare(self, request: ComparisonRequest) -> ComparisonResponse:
        """Return one supported or insufficient-evidence row per agency."""
        agency_results: list[AgencyComparison] = []
        for agency in request.agencies:
            answer = self._question_answering_service.answer(
                QuestionRequest(
                    workspace_id=request.workspace_id,
                    question=request.question,
                    agency_filters=[agency],
                    document_ids=request.document_ids,
                    limit=request.limit,
                )
            )
            agency_results.append(
                AgencyComparison(
                    agency=agency,
                    finding=answer.answer if answer.status == "answered" else None,
                    status="supported" if answer.status == "answered" else "insufficient_evidence",
                    citations=answer.claims,
                    evidence=answer.evidence,
                )
            )

        return ComparisonResponse(question=request.question, agencies=agency_results)
