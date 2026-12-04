"""Compare two Qwen models using exactly the same ranked passages per chunking method."""

import json
import platform
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from bson import ObjectId
from pymongo import UpdateOne

from tools import bilingual_lab as lab, bilingual_study as study, sentence_chunks
from veridossier.domain.questions import QuestionRequest
from veridossier.domain.search import SearchRequest, SearchResponse, SearchResult
from veridossier.evidence.validation import CitationValidator
from veridossier.generation.questions import QuestionAnsweringService
from veridossier.generation.qwen import GenerationUnavailableError, LocalQwenGenerator
from veridossier.ingestion.pdf import E5PassageTokenizer
from veridossier.retrieval.references import extract_regulatory_references
from veridossier.retrieval.service import HybridRetrievalService
from veridossier.storage.evidence import EvidenceStore

SMALL = "Qwen3-1.7B"
LARGE = "Qwen3-4B"
MODELS = {
    SMALL: (study.FROZEN["model_path"], study.FROZEN["model_sha256"]),
    LARGE: (
        "models/qwen3-4b-q4_k_m.gguf",
        "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
    ),
}


def implementation():
    return study.sha(
        study.implementation_id().encode()
        + Path(__file__).read_bytes()
        + Path(sentence_chunks.__file__).read_bytes()
        + version("pysbd").encode()
    )


def cached(expected):
    for path in sorted((study.OUT / "runs").glob("*.json"), reverse=True):
        run = json.loads(path.read_text())
        if all(run.get(k) == v for k, v in expected.items()):
            return run


def save(expected, rows):
    identifier = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    result = {
        **expected,
        "id": identifier,
        "rows": rows,
        "python": platform.python_version(),
    }
    study.write_json(study.OUT / "runs" / f"{identifier}.json", result)
    return result


def provenance(config, split, generate):
    return dict(
        config=config,
        split=split,
        generate=generate,
        implementation=implementation(),
        bank=study.sha(study.BANK.read_bytes()),
        manifest=study.sha(study.MANIFEST.read_bytes()),
        embedding=study.settings_for(config).embedding_model_name,
        model=MODELS[config.get("model", SMALL)][1] if generate else None,
    )


def workspace(config):
    settings = study.settings_for(config)
    name, db, sources = study.workspace(
        config["chunk"], config["overlap"], settings.embedding_model_name
    )
    if config.get("chunking", "fixed") == "fixed":
        return name, db, sources
    if config["chunking"] != "sentence":
        raise ValueError("Choose fixed or sentence chunking.")
    signature = study.sha(
        Path(sentence_chunks.__file__).read_bytes() + version("pysbd").encode()
    )[:12]
    target = f"{name}-sentence-{signature}"
    docs, chunks = db.database.documents, db.database.chunks
    tokenizer = None
    derived = {}
    catalogue = study.editions()
    for original_id, key in sources.items():
        edition = catalogue[key]
        # Stable IDs make a partially built study workspace safe to resume.
        doc_id = ObjectId(study.sha((target + edition["sha256"]).encode())[:24])
        derived[str(doc_id)] = key
        if docs.find_one({"_id": doc_id, "workspace_id": target}, {"_id": 1}):
            continue
        if tokenizer is None:
            tokenizer = E5PassageTokenizer(
                settings.embedding_model_name, local_files_only=True
            )
        original = docs.find_one({"_id": ObjectId(original_id), "workspace_id": name})
        data = (study.PDFS / edition["filename"]).read_bytes()
        if study.sha(data) != edition["sha256"]:
            raise ValueError(f"PDF checksum changed: {edition['filename']}")
        pdf = study.cached_pdf(data, file_name=edition["filename"], settings=settings)
        records = []
        for page in pdf.pages:
            for pos, text in enumerate(
                sentence_chunks.sentence_chunks(
                    page.text, key[1], tokenizer, config["chunk"], config["overlap"]
                ),
                1,
            ):
                chunk_id = ObjectId(
                    study.sha(f"{doc_id}/{page.page_number}/{pos}".encode())[:24]
                )
                record = dict(
                    document_id=doc_id,
                    workspace_id=target,
                    agency=original["agency"],
                    language=key[1],
                    document_title=pdf.title,
                    page_number=page.page_number,
                    passage_position=pos,
                    passage_text=text,
                    created_at=original["created_at"],
                    regulatory_references=extract_regulatory_references(
                        f"{pdf.title}\n{text}"
                    ),
                )
                records.append(
                    UpdateOne({"_id": chunk_id}, {"$setOnInsert": record}, upsert=True)
                )
        if not records:
            raise ValueError(f"No sentence chunks in {edition['filename']}")
        chunks.bulk_write(records, ordered=False)
        if chunks.count_documents(
            {"workspace_id": target, "document_id": doc_id}
        ) != len(records):
            raise ValueError("Incomplete sentence index")
        doc = {
            **original,
            "_id": doc_id,
            "workspace_id": target,
            "passage_count": len(records),
        }
        docs.update_one({"_id": doc_id}, {"$setOnInsert": doc}, upsert=True)
    return target, db, derived


def retrieve(config, split="dev", reuse=True):
    """Search once per question. Both models consume the same saved result."""
    retrieval_config = {
        **study.BASE,
        **{k: config[k] for k in ("chunk", "overlap", "k", "scope", "retriever")},
    }
    if config.get("chunking", "fixed") == "fixed" and split == "dev":
        return lab.measured(retrieval_config, generate=False, reuse=reuse)
    if config.get("chunking") == "sentence":
        retrieval_config["chunking"] = "sentence"
    expected = provenance(retrieval_config, split, False)
    if reuse and (prior := cached(expected)):
        return prior
    name, db, sources = workspace(retrieval_config)
    search = HybridRetrievalService(db, study.settings_for(retrieval_config))
    rows = []
    for pair in study.load_bank():
        if pair["split"] != split:
            continue
        for lang, question in pair["question"].items():
            before = perf_counter()
            hits = search.search(
                SearchRequest(workspace_id=name, query=question, limit=config["k"])
            ).results
            elapsed = perf_counter() - before
            passages = [
                dict(
                    chunk=h.chunk_id,
                    text=h.passage_text,
                    page=h.page_number,
                    product=sources[h.document_id][0],
                    lang=sources[h.document_id][1],
                )
                for h in hits
            ]
            pages = {e["page"] for e in pair.get("evidence", {}).get(lang, [])}
            rank = next(
                (
                    i
                    for i, p in enumerate(passages, 1)
                    if p["product"] == pair["product"]
                    and p["lang"] == lang
                    and p["page"] in pages
                ),
                None,
            )
            rows.append(
                dict(
                    intent=pair["intent"],
                    product=pair["product"],
                    lang=lang,
                    question=question,
                    answerable=pair["answerable"],
                    rank=rank,
                    status="retrieval",
                    answer="",
                    claims=[],
                    evidence=passages,
                    seconds=round(elapsed, 3),
                )
            )
    return save(expected, rows)


class SavedPassages:
    """Serve the saved ranking and verify each passage against the indexed edition."""

    def __init__(self, store, name, rows, sources):
        self.responses = {}
        for row in rows:
            hits = []
            for i, saved in enumerate(row["evidence"], 1):
                chunk = store.get_chunk(chunk_id=saved["chunk"], workspace_id=name)
                if (chunk.passage_text, chunk.page_number) != (
                    saved["text"],
                    saved["page"],
                ) or sources[chunk.document_id] != (saved["product"], saved["lang"]):
                    raise ValueError("Indexed evidence differs from the saved ranking.")
                hits.append(
                    SearchResult(
                        **chunk.model_dump(),
                        semantic_rank=None,
                        keyword_rank=None,
                        hybrid_rank=i,
                        hybrid_score=0,
                    )
                )
            self.responses[name, row["question"]] = SearchResponse(
                workspace_id=name, query=row["question"], results=hits
            )

    def search(self, request):
        return self.responses[request.workspace_id, request.query]


def answers(config, retrieval, split="dev", reuse=True):
    if retrieval is not None and (
        retrieval["split"] != split
        or retrieval["generate"]
        or any(
            retrieval["config"].get(k, "fixed" if k == "chunking" else None)
            != config.get(k, "fixed" if k == "chunking" else None)
            for k in ("chunking", "chunk", "overlap", "scope", "k", "retriever")
        )
    ):
        raise ValueError("The saved retrieval run does not match this setting.")
    if config == study.BASE and split == "dev" and reuse:
        baseline = lab.measured(config, generate=True)
        if [(r["question"], r["evidence"]) for r in baseline["rows"]] != [
            (r["question"], r["evidence"]) for r in retrieval["rows"]
        ]:
            raise ValueError("The baseline used different passages.")
        return baseline
    expected = provenance(config, split, True)
    expected["retrieval_run"] = retrieval["id"] if retrieval else None
    if reuse and (prior := cached(expected)):
        return prior
    model = config.get("model", SMALL)
    path, checksum = MODELS[model]
    settings = study.settings_for(config).model_copy(
        update={
            "generation_model_path": study.ROOT / path,
            "generation_model_ref": study.FROZEN["model_reference"] if model == SMALL else "Qwen/Qwen3-4B-GGUF:Q4_K_M",
            "generation_model_checksum": checksum,
        }
    )
    if study.model_digest(settings.generation_model_path) != checksum:
        raise ValueError(f"Wrong model checksum for {path}")
    generator = LocalQwenGenerator(settings)
    if retrieval is not None:
        name, db, sources = workspace(config)
        store = EvidenceStore(db)
        ask = QuestionAnsweringService(
            retrieval_service=SavedPassages(store, name, retrieval["rows"], sources),
            generator=generator,
            citation_validator=CitationValidator(store),
            settings=settings,
        )
        inputs = retrieval["rows"]
    else:
        if config["retriever"] != "model-only":
            raise ValueError("A RAG run requires saved passages.")
        inputs = [
            dict(
                intent=p["intent"],
                product=p["product"],
                lang=lang,
                question=q,
                answerable=p["answerable"],
                rank=None,
                evidence=[],
                seconds=0,
            )
            for p in study.load_bank()
            if p["split"] == split
            for lang, q in p["question"].items()
        ]
    rows = []
    for source in inputs:
        row = {**source, "answer": "", "claims": []}
        before = perf_counter()
        try:
            if retrieval is None:
                prompt = (
                    "/no_think\nAnswer this question from memory in its language. If uncertain, explicitly abstain. "
                    "Return JSON with the answer text and an empty claims array.\n"
                    + row["question"]
                )
                row.update(
                    status="model-only", answer=generator.generate(prompt).answer
                )
            else:
                answer = ask.answer(
                    QuestionRequest(
                        workspace_id=name, question=row["question"], limit=config["k"]
                    )
                )
                row.update(
                    status=answer.status,
                    answer=answer.answer,
                    claims=[c.model_dump() for c in answer.claims],
                    routed=answer.response_language,
                    timings=answer.timings_ms.model_dump(),
                )
        except GenerationUnavailableError as exc:
            row.update(status="error", error=str(exc)[-1200:])
        # Include the saved search time so latency remains comparable across models.
        row["seconds"] = round(source["seconds"] + perf_counter() - before, 3)
        rows.append(row)
    return save(expected, rows)


def held_out(path, seeds):
    frozen = json.loads(Path(path).read_text())
    config = frozen["config"]
    if config == study.BASE:
        return study.held_out(path, seeds)
    expected = provenance(config, "dev", True)
    if any(
        expected[k] != frozen[k]
        for k in ("bank", "manifest", "implementation", "model", "embedding")
    ):
        raise ValueError("The frozen experiment changed. Review development again.")
    retrieval = retrieve(config, "test")
    runs = []
    for seed in seeds:
        candidate = {**config, "seed": seed}
        runs.append(answers(candidate, retrieval, "test"))
        runs.append(answers({**candidate, "retriever": "model-only"}, None, "test"))
    return runs
