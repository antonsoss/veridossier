"""Compare two Qwen prompts on the same verified development passages."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pypdfium2 as pdfium

from tools import bilingual_study as study
from veridossier.domain.evidence import EvidenceChunk
from veridossier.domain.questions import QuestionRequest
from veridossier.domain.search import SearchResponse, SearchResult
from veridossier.evidence.validation import CitationValidator
from veridossier.generation.questions import QuestionAnsweringService
from veridossier.generation.qwen import GenerationUnavailableError, LocalQwenGenerator
from veridossier.storage.evidence import EvidenceNotFoundError

CHECKLIST = (
    "Answer every part of the question. Before returning JSON, check each requested fact "
    "against the passage. Match the named study, group and population. Keep each number "
    "with its unit and preserve negation. If the evidence lacks a requested fact, follow "
    "the existing rule for insufficient evidence."
)
# Inclusive source boundaries, in reading order. Each table heading and row is
# supplied verbatim, including the other trial or group column.
EXCERPTS = {
    "aristotle-enrolment": {
        "en": (
            47,
            [("Study ARISTOTLE", "AVERROES"), ("Randomized Subjects", "18,201 5,598")],
        ),
        "fr": (
            51,
            [
                ("Étude ARISTOTLE", "AVERROES"),
                (
                    "Sujets ayant fait l’objet de la répartition aléatoire",
                    "18 201 5 598",
                ),
            ],
        ),
    },
    "ventolin-counter": {
        "en": (
            7,
            [
                ("VENTOLIN HFA is available in", "dose formats."),
                ("VENTOLIN HFA does not incorporate", "remaining in the inhaler."),
            ],
        ),
        "fr": (
            7,
            [
                ("VENTOLIN HFA est offert en", "200 doses."),
                ("VENTOLIN HFA n’est pas doté", "restent dans l’inhalateur."),
            ],
        ),
    },
    "advance-surgery": {
        "en": (
            43,
            [
                (
                    "In the ADVANCE-3 study, patients",
                    "as recommended in many countries worldwide.",
                )
            ],
        ),
        "fr": (
            48,
            [
                (
                    "Dans l’étude ADVANCE-3, des patients",
                    "posologie recommandée dans de nombreux pays.",
                )
            ],
        ),
    },
    # Negative control: trial-wide mean ages, no Ottawa-specific median.
    "advance-site-age": {
        "en": (44, [("Table 15 – Summary of Patient Demographics", "47/53 46/54")]),
        "fr": (49, [("Tableau 15 – Résumé des données démographiques", "47/53 46/54")]),
    },
}

RECORDED = study.ROOT / "evals/prompt-comparison"
WORKSPACE = "verified-development-passages"


class PagePassages:
    """Supply exact source excerpts through the application's search and citation interfaces."""

    def __init__(self, edition, page, bounds):
        path = study.PDFS / edition["filename"]
        if study.sha(path.read_bytes()) != edition["sha256"]:
            raise ValueError(f"Wrong PDF edition: {path.name}")
        with pdfium.PdfDocument(path) as doc:
            text = " ".join(doc[page - 1].get_textpage().get_text_bounded().split())
        self.chunks = {}
        for position, (start, end) in enumerate(bounds, 1):
            if text.count(start) != 1:
                raise ValueError(
                    f"Ambiguous or missing start on {path.name} p. {page}: {start}"
                )
            left = text.index(start)
            right = text.index(end, left) + len(end)
            passage = text[left:right]
            identifier = study.sha(f"{edition['sha256']}/{page}/{passage}".encode())[
                :24
            ]
            self.chunks[identifier] = EvidenceChunk(
                chunk_id=identifier,
                document_id=edition["sha256"][:24],
                workspace_id=WORKSPACE,
                document_title=edition["filename"],
                agency="Health Canada",
                language=edition["language"],
                page_number=page,
                passage_position=position,
                passage_text=passage,
            )

    def search(self, request):
        if request.workspace_id != WORKSPACE:
            raise ValueError("Wrong study workspace")
        hits = [
            SearchResult(
                **c.model_dump(),
                semantic_rank=None,
                keyword_rank=None,
                hybrid_rank=i,
                hybrid_score=0,
            )
            for i, c in enumerate(self.chunks.values(), 1)
        ]
        return SearchResponse(
            workspace_id=WORKSPACE, query=request.query, results=hits[: request.limit]
        )

    def get_chunk(self, *, chunk_id, workspace_id):
        if workspace_id != WORKSPACE or chunk_id not in self.chunks:
            raise EvidenceNotFoundError("Unknown study passage")
        return self.chunks[chunk_id]


class PromptTrial:
    """Record model output before the application checks citations and formats the answer."""

    def __init__(self, generator, condition):
        self.generator = generator
        self.condition = condition
        self.raw = None
        self.prompt_hash = None

    def generate(self, prompt):
        if self.condition == "Checklist":
            marker = "\n\nQuestion:\n"
            if prompt.count(marker) != 1:
                raise ValueError(
                    "The application prompt has changed. Check insertion point."
                )
            prompt = prompt.replace(marker, f"\n- {CHECKLIST}{marker}", 1)
        self.prompt_hash = study.sha(prompt.encode())
        self.raw = self.generator.generate(prompt)
        return self.raw


def run():
    settings = study.settings_for(study.BASE)
    model = study.model_digest(settings.generation_model_path)
    if model != study.FROZEN["model_sha256"]:
        raise ValueError("This experiment requires the frozen Qwen3-1.7B model.")
    generator = LocalQwenGenerator(settings)
    pairs = {p["intent"]: p for p in study.load_bank() if p["split"] == "dev"}
    editions = study.editions()
    inputs, rows = [], []
    for intent, sides in EXCERPTS.items():
        pair = pairs[intent]
        for lang, (page, bounds) in sides.items():
            edition = editions[pair["product"], lang]
            packet = PagePassages(edition, page, bounds)
            item = {
                "intent": intent,
                "language": lang,
                "question": pair["question"][lang],
                "answerable": pair["answerable"],
                "filename": edition["filename"],
                "page": page,
                "pdf_sha256": edition["sha256"],
                "passages": [c.passage_text for c in packet.chunks.values()],
            }
            inputs.append(item)
            for condition in ("Current", "Checklist"):
                trial = PromptTrial(generator, condition)
                service = QuestionAnsweringService(
                    retrieval_service=packet,
                    generator=trial,
                    citation_validator=CitationValidator(packet),
                    settings=settings,
                )
                result = {"intent": intent, "language": lang, "prompt": condition}
                try:
                    answer = service.answer(
                        QuestionRequest(
                            workspace_id=WORKSPACE, question=item["question"]
                        )
                    )
                    result.update(
                        status=answer.status,
                        answer=answer.answer,
                        claims=[c.model_dump() for c in answer.claims],
                        raw_answer=trial.raw.answer,
                        raw_claims=[c.model_dump() for c in trial.raw.claims],
                    )
                except GenerationUnavailableError as exc:
                    result.update(status="error", error=str(exc), answer="", claims=[])
                rows.append({**result, "prompt_sha256": trial.prompt_hash})
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "split": "dev",
        "model": "Qwen3-1.7B Q4_K_M",
        "model_sha256": model,
        "settings": study.BASE,
        "extra_instruction": CHECKLIST,
        "application_sha256": study.implementation_id(),
        "experiment_sha256": study.sha(Path(__file__).read_bytes()),
        "bank_sha256": study.sha(study.BANK.read_bytes()),
        "inputs": inputs,
        "responses": rows,
    }


def run_and_save():
    result = run()
    out = (
        study.OUT
        / "prompt-comparison"
        / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f") + ".json")
    )
    study.write_json(out, result)
    errors = [row for row in result["responses"] if row["status"] == "error"]
    if len(errors) == len(result["responses"]):
        raise RuntimeError(
            f"All generations failed. Outputs at {out}. First error: {errors[0]['error']}"
        )
    return out


def load_recorded():
    return json.loads((RECORDED / "results.json").read_text())


if __name__ == "__main__":
    print(run_and_save())
