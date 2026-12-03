"""Run the French VENTOLIN citation check with verified source passages."""

import json
import re
from dataclasses import asdict
from datetime import UTC, datetime

from tools import bilingual_study as study
from tools import model_chunking as experiment
from tools import prompt_experiment as prompt_test
from veridossier.domain.questions import QuestionRequest
from veridossier.evidence.validation import CitationValidator
from veridossier.generation.questions import QuestionAnsweringService, QuoteOption
from veridossier.generation.qwen import LocalQwenGenerator
from veridossier.storage.evidence import EvidenceStore

CITATION_RULE = (
    "Pour chaque fait demandé, ajoutez un objet distinct dans claims. "
    "Dans chaque objet, utilisez comme statement la phrase française qui prouve ce fait. "
    "Copiez son chunk_id, son quote_id et sa citation exacte depuis les options fournies. "
    "Répondez en français à partir de ces affirmations. "
    "Si un fait demandé manque dans les passages, abstenez-vous."
)
RECORDED = study.ROOT / "evals" / "ventolin-citations.json"


class CitationPrompt(QuestionAnsweringService):
    def _build_prompt(self, question, evidence, quote_options, language):
        return (
            super()._build_prompt(question, evidence, quote_options, language)
            + "\n"
            + CITATION_RULE
        )


class QuotePerPart(CitationPrompt):
    """Choose a source sentence for each part of this French development question."""

    def _build_quote_options(self, question, evidence):
        sentences = [
            (chunk.chunk_id, sentence.strip())
            for chunk in evidence
            for sentence in re.split(r"(?<=[.!?;])\s+", chunk.passage_text)
            if sentence.strip().endswith((".", "!", "?", ";"))
        ]
        if not sentences:
            return []
        options = []
        for part in re.split(r"\s+et\s+", question.casefold()):
            terms = self._important_terms(part)
            # For a count, prefer a number followed by the unit in the question.
            unit = re.search(r"\bcombien de (\w+)", part)
            count = re.compile(r"\b\d+\s+" + unit[1] + r"\b") if unit else None

            def score(item, count=count, terms=terms):
                text = item[1].casefold()
                return bool(count and count.search(text)), sum(t in text for t in terms)

            chunk_id, quote = max(sentences, key=score)
            if not any(option.quote == quote for option in options):
                options.append(
                    QuoteOption(f"quote-{len(options) + 1:03d}", chunk_id, quote)
                )
        return options


def run():
    settings = study.settings_for(study.BASE)
    model_hash = study.model_digest(settings.generation_model_path)
    if model_hash != study.FROZEN["model_sha256"]:
        raise ValueError("This experiment requires the recorded Qwen3-1.7B model.")
    generator = LocalQwenGenerator(settings)
    pair = next(
        p
        for p in study.load_bank()
        if p["intent"] == "ventolin-counter" and p["split"] == "dev"
    )
    question = pair["question"]["fr"]
    edition = study.editions()[pair["product"], "fr"]
    page, bounds = prompt_test.EXCERPTS[pair["intent"]]["fr"]

    def measure(label, service_class, search, store, workspace):
        trace = prompt_test.PromptTrial(generator, "Current")
        service = service_class(
            retrieval_service=search,
            generator=trace,
            citation_validator=CitationValidator(store),
            settings=settings,
        )
        response = service.answer(
            QuestionRequest(workspace_id=workspace, question=question)
        )
        return {
            "condition": label,
            "prompt_sha256": trace.prompt_hash,
            "evidence_ids": [c.chunk_id for c in response.evidence],
            "quote_options": [
                asdict(q)
                for q in service._build_quote_options(question, response.evidence)
            ],
            "draft": trace.raw.answer,
            "draft_claims": [c.model_dump() for c in trace.raw.claims],
            "status": response.status,
            "displayed": response.answer,
            "displayed_claims": [c.model_dump() for c in response.claims],
        }

    rows = []
    for label, service_class, excerpts in (
        ("Current prompt", QuestionAnsweringService, bounds),
        ("One citation per fact", CitationPrompt, bounds),
        ("Passages reversed", CitationPrompt, bounds[::-1]),
        ("Counter passage removed", CitationPrompt, bounds[:1]),
    ):
        packet = prompt_test.PagePassages(edition, page, excerpts)
        rows.append(
            measure(label, service_class, packet, packet, prompt_test.WORKSPACE)
        )

    # Replay the baseline's normal top five in their original order and validate against MongoDB.
    retrieved = experiment.retrieve(study.BASE)
    sample = next(
        r
        for r in retrieved["rows"]
        if r["intent"] == pair["intent"] and r["lang"] == "fr"
    )
    name, db, sources = experiment.workspace(study.BASE)
    store = EvidenceStore(db)
    top_five = experiment.SavedPassages(store, name, [sample], sources)
    for label, service_class in (
        ("Normal search, current prompt", QuestionAnsweringService),
        ("Normal search, citation prompt", CitationPrompt),
        ("Normal search, one quote option per question part", QuotePerPart),
    ):
        rows.append(measure(label, service_class, top_five, store, name))
    return {
        "question": question,
        "split": "dev",
        "language": "fr",
        "model": "Qwen3-1.7B Q4_K_M",
        "settings": study.BASE,
        "model_sha256": model_hash,
        "filename": edition["filename"],
        "pdf_sha256": edition["sha256"],
        "page": page,
        "application_sha256": study.implementation_id(),
        "retrieval_run": retrieved["id"],
        "instruction": CITATION_RULE,
        "trials": rows,
    }


def run_and_save():
    result = run()
    path = (
        study.OUT
        / "ventolin-citations"
        / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f") + ".json")
    )
    study.write_json(path, result)
    return path


def load_recorded():
    return json.loads(RECORDED.read_text())


if __name__ == "__main__":
    print(run_and_save())
