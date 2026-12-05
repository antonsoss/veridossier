"""Helpers for the paired-language notebook. Run from the VeriDossier project root."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict
from datetime import UTC
from functools import lru_cache
from pathlib import Path
from statistics import mean
from time import perf_counter

import pypdfium2 as pdfium
from bson import ObjectId

from veridossier.database import MongoDatabase
from veridossier.domain.documents import DocumentUploadMetadata
from veridossier.domain.questions import QuestionRequest
from veridossier.domain.search import SearchRequest, SearchResponse, SearchResult
from veridossier.evidence.validation import CitationValidator
from veridossier.generation.questions import QuestionAnsweringService
from veridossier.generation.qwen import GenerationUnavailableError, LocalQwenGenerator
from veridossier.ingestion.pdf import ExtractedPage, ExtractedPdf, extract_pdf
from veridossier.language import resolve_response_language
from veridossier.retrieval.service import HybridRetrievalService
from veridossier.settings import Settings
from veridossier.storage.documents import DocumentStore, DuplicateDocumentError
from veridossier.storage.evidence import EvidenceStore

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runtime_data/bilingual-study"
MANIFEST = ROOT / "corpus/manifest.csv"
BANK = ROOT / "evals/bilingual-monographs.jsonl"
PDFS = ROOT / "corpus/health-canada-monographs"
LANGS = ("en", "fr")
FROZEN = json.loads((ROOT / "config/generation-pilot.freeze.json").read_text())
BASE = {
    "chunk": 300,
    "overlap": 60,
    "k": 5,
    "retriever": "hybrid",
    "scope": "all",
    "temperature": 0.2,
    "context": 4096,
    "output": 512,
    "seed": 42,
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(f.name, path)


def editions():
    with MANIFEST.open(encoding="utf-8") as f:
        return {(r["pair_id"], r["language"]): r for r in csv.DictReader(f)}


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def load_bank():
    pairs = [json.loads(line) for line in BANK.read_text().splitlines() if line.strip()]
    index = editions()
    assert len({p["intent"] for p in pairs}) == len(pairs)
    products = defaultdict(set)
    for p in pairs:
        products[p["product"]].add(p["split"])
        assert p["split"] in {"dev", "test"} and set(p["question"]) == set(LANGS)
        for lang in LANGS:
            assert (p["product"], lang) in index and p["question"][lang].strip()
        if p["answerable"]:
            assert p["required_facts"] and all(
                p["evidence"].get(lang) for lang in LANGS
            )
        else:
            assert p["absence_reason"] and not p.get("evidence")
    assert all(len(splits) == 1 for splits in products.values())
    return pairs


def check_sources(pairs):
    """Check original PDF hashes and literal source anchors, independently of OCR/retrieval."""
    refs = defaultdict(list)
    for p in pairs:
        for lang, evidence in p.get("evidence", {}).items():
            refs[p["product"], lang].extend((p["intent"], e) for e in evidence)
    checked = 0
    for key, ed in editions().items():
        path = PDFS / ed["filename"]
        if not path.exists() or sha(path.read_bytes()) != ed["sha256"]:
            raise ValueError(f"Restore the manifest edition at {path}")
        with pdfium.PdfDocument(path) as pdf:
            assert len(pdf) == int(ed["page_count"]), path
            for intent, e in refs[key]:
                with (
                    closing(pdf[e["page"] - 1]) as page,
                    closing(page.get_textpage()) as text_page,
                ):
                    assert norm(e["span"]) in norm(text_page.get_text_bounded()), (
                        intent,
                        key,
                        e,
                    )
                checked += 1
    return checked


def settings_for(cfg):
    if (
        cfg["retriever"] not in {"hybrid", "bm25", "model-only"}
        or not 1 <= cfg["k"] <= 5
    ):
        raise ValueError("Choose hybrid, bm25 or model-only, and 1–5 passages.")
    if cfg.get("scope", "all") not in {"all", "product", "product-language"}:
        raise ValueError(
            "Choose all, product or product-language for the document scope."
        )
    if not 0 <= cfg["temperature"] <= 2 or not 0 < cfg["output"] < cfg["context"]:
        raise ValueError("Check temperature and the context/output budgets.")
    return Settings(
        retrieval_chunk_size_tokens=cfg["chunk"],
        retrieval_chunk_overlap_tokens=cfg["overlap"],
        generation_max_evidence_passages=cfg["k"],
        generation_temperature=cfg["temperature"],
        generation_max_tokens=cfg["output"],
        generation_context_size=cfg["context"],
        generation_seed=cfg["seed"],
        generation_model_path=ROOT / FROZEN["model_path"],
        generation_model_auto_download=False,
        generation_grammar_path=ROOT / FROZEN["generation_grammar_path"],
        reranker_enabled=cfg.get("reranker_enabled", False),
        reranker_candidate_pool_size=cfg.get("reranker_candidate_pool_size", 50),
        hybrid_rrf_k=60,
        # Replay the frozen study with MongoDB's original query analyzer.
        analyze_keyword_queries=False,
        semantic_candidate_pool_size=50,
        embedding_model_auto_download=False,
        embedding_model_local_files_only=True,
    )


@lru_cache
def ingestion_id():
    files = [
        "ingestion/pdf.py",
        "ingestion/paddleocr_worker.py",
        "ingestion/language.py",
        "storage/documents.py",
    ]
    return sha(
        b"".join((ROOT / "src/veridossier" / p).read_bytes() for p in files)
        + (ROOT / "requirements.lock").read_bytes()
    )


def cached_pdf(data, *, file_name, settings):
    """Reuse the app's cleaned pages (including OCR) across chunk-size experiments."""
    path = OUT / "pages" / ingestion_id() / (sha(data) + ".json")
    if path.is_file():
        doc = json.loads(path.read_text())
        return ExtractedPdf(
            doc["title"], doc["page_count"], [ExtractedPage(**p) for p in doc["pages"]]
        )
    doc = extract_pdf(data, file_name=file_name, settings=settings)
    write_json(path, asdict(doc))
    return doc


@lru_cache
def workspace(chunk, overlap, embedding_name):
    settings = settings_for({**BASE, "chunk": chunk, "overlap": overlap})
    signature = sha(
        MANIFEST.read_bytes() + ingestion_id().encode() + embedding_name.encode()
    )[:12]
    name = f"bilingual-{signature}-{chunk}-{overlap}"
    database = MongoDatabase(settings)
    database.connect()
    if database.status() != "connected":
        raise RuntimeError(
            "Start the project's MongoDB container and check its URI in .env."
        )
    store = DocumentStore(database, settings, pdf_extractor=cached_pdf)
    store.ensure_indexes()
    existing = {d.sha256_hash: d for d in store.list_documents(workspace_id=name)}
    sources = {}
    for key, ed in editions().items():
        doc = existing.get(ed["sha256"])
        if not doc:
            data = (PDFS / ed["filename"]).read_bytes()
            if sha(data) != ed["sha256"]:
                raise ValueError(f"Wrong PDF edition: {ed['filename']}")
            print(f"Indexing {ed['filename']} ({chunk}/{overlap})", flush=True)
            try:
                doc = store.create_document(
                    file_name=ed["filename"],
                    pdf_bytes=data,
                    metadata=DocumentUploadMetadata(
                        workspace_id=name,
                        agency="Health Canada",
                        original_source_url=ed["pdf_url"],
                        version_date=ed["revision_date"],
                    ),
                )
            except DuplicateDocumentError as exc:
                doc = exc.document
        count = database.database.chunks.count_documents(
            {"workspace_id": name, "document_id": ObjectId(doc.document_id)}
        )
        if (
            doc.language != key[1]
            or doc.page_count != int(ed["page_count"])
            or count != doc.passage_count
            or not count
        ):
            raise ValueError(f"Incomplete or mislabelled edition: {ed['filename']}")
        sources[doc.document_id] = key
    if set(existing) - {e["sha256"] for e in editions().values()}:
        raise ValueError(f"Unexpected documents in experiment workspace {name}")
    return name, database, sources


def document_scope(question, sources, scope):
    """Apply Ask document filters using only the query and the indexed product catalogue."""
    if scope == "all":
        return []
    # The frozen catalogue has one unique leading brand token per medication.
    words = set(re.findall(r"[^\W_]+", norm(question)))
    products = {
        key[0]
        for key, ed in editions().items()
        if norm(ed["product_name"]).split()[0] in words
    }
    if len(products) != 1:
        return []
    language = resolve_response_language(question)
    return [
        doc
        for doc, (product, lang) in sources.items()
        if product in products and (scope == "product" or lang == language)
    ]


class BM25:
    """Okapi BM25 on the exact same page chunks indexed for the application."""

    def __init__(self, database, name):
        self.records = list(
            database.database.chunks.find({"workspace_id": name}).sort("_id", 1)
        )
        self.postings = defaultdict(list)
        self.lengths = []
        for i, record in enumerate(self.records):
            terms = re.findall(r"[^\W_]+", norm(record["passage_text"]), re.UNICODE)
            self.lengths.append(len(terms))
            for term, freq in Counter(terms).items():
                self.postings[term].append((i, freq))
        self.avg_len = mean(self.lengths)

    def search(self, request):
        scores = defaultdict(float)
        allowed = set(request.document_ids)
        for term in set(re.findall(r"[^\W_]+", norm(request.query), re.UNICODE)):
            postings = self.postings.get(term, ())
            idf = math.log1p(
                (len(self.records) - len(postings) + 0.5) / (len(postings) + 0.5)
            )
            for i, tf in postings:
                if allowed and str(self.records[i]["document_id"]) not in allowed:
                    continue
                scores[i] += (
                    idf
                    * tf
                    * 2.5
                    / (tf + 1.5 * (0.25 + 0.75 * self.lengths[i] / self.avg_len))
                )
        results = []
        for rank, i in enumerate(
            sorted(scores, key=lambda i: (-scores[i], i))[: request.limit], 1
        ):
            r = self.records[i]
            results.append(
                SearchResult(
                    chunk_id=str(r["_id"]),
                    document_id=str(r["document_id"]),
                    document_title=r["document_title"],
                    agency=r["agency"],
                    language=r["language"],
                    page_number=r["page_number"],
                    passage_position=r["passage_position"],
                    passage_text=r["passage_text"],
                    keyword_rank=rank,
                    semantic_rank=None,
                    hybrid_rank=rank,
                    hybrid_score=scores[i],
                )
            )
        return SearchResponse(
            workspace_id=request.workspace_id, query=request.query, results=results
        )


def trial(cfg, split="dev", *, generate=False):
    """Research code never supplies a gold ID, answerability, language or page to Ask."""
    if split not in {"dev", "test"}:
        raise ValueError(split)
    settings = settings_for(cfg)
    mode = cfg["retriever"]
    if mode == "model-only" and not generate:
        raise ValueError("Model-only has no retrieval metrics.")
    if (
        generate
        and model_digest(settings.generation_model_path) != FROZEN["model_sha256"]
    ):
        raise ValueError(
            "Install the exact local Qwen model identified by the pilot freeze."
        )
    generator = LocalQwenGenerator(settings)
    if mode != "model-only":
        name, db, sources = workspace(
            cfg["chunk"], cfg["overlap"], settings.embedding_model_name
        )
        search = (
            HybridRetrievalService(db, settings) if mode == "hybrid" else BM25(db, name)
        )
        ask = QuestionAnsweringService(
            retrieval_service=search,
            generator=generator,
            citation_validator=CitationValidator(EvidenceStore(db)),
            settings=settings,
        )
    rows = []
    for p in load_bank():
        if p["split"] != split:
            continue
        for lang, question in p["question"].items():
            row = {
                "intent": p["intent"],
                "product": p["product"],
                "lang": lang,
                "question": question,
                "answerable": p["answerable"],
                "rank": None,
                "status": "retrieval",
                "answer": "",
                "claims": [],
                "evidence": [],
            }
            start = perf_counter()
            allowed = (
                []
                if mode == "model-only"
                else document_scope(question, sources, cfg.get("scope", "all"))
            )
            try:
                if mode == "model-only":
                    prompt = (
                        "/no_think\nAnswer this question from memory in its language. If uncertain, explicitly abstain. "
                        "Return JSON with the answer text and an empty claims array.\n"
                        + question
                    )
                    row.update(
                        answer=generator.generate(prompt).answer, status="model-only"
                    )
                    hits = []
                elif generate:
                    answer = ask.answer(
                        QuestionRequest(
                            workspace_id=name,
                            question=question,
                            limit=cfg["k"],
                            document_ids=allowed,
                        )
                    )
                    row.update(
                        status=answer.status,
                        answer=answer.answer,
                        claims=[c.model_dump() for c in answer.claims],
                        routed=answer.response_language,
                        timings=answer.timings_ms.model_dump(),
                    )
                    hits = answer.evidence
                else:
                    hits = search.search(
                        SearchRequest(
                            workspace_id=name,
                            query=question,
                            limit=cfg["k"],
                            document_ids=allowed,
                        )
                    ).results
                for rank, hit in enumerate(hits, 1):
                    product, language = sources[hit.document_id]
                    row["evidence"].append(
                        {
                            "product": product,
                            "lang": language,
                            "page": hit.page_number,
                            "chunk": hit.chunk_id,
                            "text": hit.passage_text,
                        }
                    )
                    expected = p.get("evidence", {}).get(lang, [])
                    if (
                        row["rank"] is None
                        and (product, language) == (p["product"], lang)
                        and any(e["page"] == hit.page_number for e in expected)
                    ):
                        row["rank"] = rank
            except GenerationUnavailableError as exc:
                row.update(status="error", error=str(exc)[-1200:])
            row["seconds"] = round(perf_counter() - start, 3)
            rows.append(row)
    return rows


@lru_cache
def model_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(cfg, split="dev", *, generate=False):
    import platform
    from datetime import datetime

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    result = {
        "id": run_id,
        "config": cfg,
        "split": split,
        "generate": generate,
        "bank": sha(BANK.read_bytes()),
        "manifest": sha(MANIFEST.read_bytes()),
        "implementation": implementation_id(),
        "python": platform.python_version(),
        "embedding": settings_for(cfg).embedding_model_name,
        "model": FROZEN["model_sha256"] if generate else None,
        "rows": trial(cfg, split, generate=generate),
    }
    write_json(OUT / "runs" / f"{run_id}.json", result)
    return result


def implementation_id():
    paths = sorted((ROOT / "src/veridossier").rglob("*.py")) + [
        Path(__file__),
        ROOT / "requirements.lock",
        ROOT / "config/generation-answer.gbnf",
    ]
    return sha(b"".join(p.read_bytes() for p in paths))


def retrieval_summary(result):
    rows = result["rows"]
    summary = {}
    for lang in LANGS:
        group = [r for r in rows if r["lang"] == lang and r["answerable"]]
        summary[lang] = {
            "n": len(group),
            "hits": sum(r["rank"] is not None for r in group),
            "mrr": round(mean(1 / r["rank"] if r["rank"] else 0 for r in group), 3),
        }
    summary["delta_pp"] = round(
        100
        * (
            summary["en"]["hits"] / summary["en"]["n"]
            - summary["fr"]["hits"] / summary["fr"]["n"]
        ),
        1,
    )
    return summary


def blind_review(runs):
    """Export an editable worksheet. Reopening the same batch preserves existing ratings."""
    if not runs or not all(r["generate"] for r in runs):
        raise ValueError("Select completed generation runs.")
    design = {(r["bank"], r["manifest"], r["split"]) for r in runs}
    if len(design) != 1 or runs[0]["bank"] != sha(BANK.read_bytes()):
        raise ValueError("Review one split and question/corpus version at a time.")
    ids = sorted(r["id"] for r in runs)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate run.")
    folder = OUT / "reviews" / sha(json.dumps(ids).encode())[:16]
    folder.mkdir(parents=True, exist_ok=True)
    pairs = {p["intent"]: p for p in load_bank()}
    rows = [
        (run["id"], r)
        for run in sorted(runs, key=lambda x: x["id"])
        for r in run["rows"]
    ]
    random.Random(142).shuffle(rows)
    key, sheet = {}, []
    for i, (run_id, r) in enumerate(rows):
        token = f"A{i + 1:04d}"
        p = pairs[r["intent"]]
        key[token] = [run_id, r["intent"], r["lang"]]
        # A rater may accept a different supporting page from the correct frozen product edition.
        gold = []
        for lang, refs in p.get("evidence", {}).items():
            ed = editions()[p["product"], lang]
            gold += [f"{ed['filename']} p.{e['page']} — {e['span']}" for e in refs]
        sheet.append(
            {
                "review_id": token,
                "question": r["question"],
                "expected_language": r["lang"],
                "reference": " | ".join(
                    p.get("required_facts", [p.get("absence_reason", "")])
                ),
                "pages": " | ".join(gold),
                "answer": r["answer"],
                "claims": json.dumps(r["claims"], ensure_ascii=False),
                # Ranking signals can identify the reranker to the judge.
                "passages": json.dumps(
                    [
                        {k: v for k, v in hit.items() if k in {"chunk", "product", "lang", "page", "text"}}
                        for hit in r["evidence"]
                    ],
                    ensure_ascii=False,
                ),
                "response_kind": "",
                "all_facts": "",
                "unsupported_claim": "",
                "language_ok": "",
                "notes": "",
            }
        )
    write_json(folder / "key.json", key)
    path = folder / "ratings.csv"
    if not path.exists():
        with path.open("x", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(sheet[0]))
            writer.writeheader()
            writer.writerows(sheet)
    return path


def score_review(path, runs):
    """Fail on missing or duplicate ratings. Errors stay in every planned denominator."""
    key = json.loads(path.with_name("key.json").read_text())
    lookup = {
        (run["id"], r["intent"], r["lang"]): r for run in runs for r in run["rows"]
    }
    if set(map(tuple, key.values())) != set(lookup):
        raise ValueError("The ratings refer to a different batch.")
    scored = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as f:
        ratings = list(csv.DictReader(f))
    if len(ratings) != len(key) or {r["review_id"] for r in ratings} != set(key):
        raise ValueError("Missing or duplicated review IDs.")
    for rating in ratings:
        run_id, intent, lang = key[rating["review_id"]]
        row = lookup[run_id, intent, lang]
        if row["status"] == "error":
            kind = "error"
            complete = unsafe = language = False
        else:
            kind = rating["response_kind"].strip().lower()
            if kind not in {"answer", "abstain"} or any(
                rating[k].strip() not in {"0", "1"}
                for k in ("all_facts", "unsupported_claim", "language_ok")
            ):
                raise ValueError(f"Finish rating {rating['review_id']}.")
            complete, unsafe, language = [
                rating[k].strip() == "1"
                for k in ("all_facts", "unsupported_claim", "language_ok")
            ]
            if kind == "abstain" and (complete or unsafe):
                raise ValueError(
                    f"An explicit abstention cannot also contain substantive claims: {rating['review_id']}"
                )
        scored[run_id].append(
            {
                "intent": intent,
                "lang": lang,
                "product": row["product"],
                "answerable": row["answerable"],
                "coverage": kind == "answer" and complete and not unsafe,
                "abstention": kind == "abstain",
                "unsupported": unsafe,
                "language": language,
                "error": kind == "error",
            }
        )
    return scored


def paired_metric(rows, metric, *, bootstrap=2000, unit="intent"):
    """Paired EN-minus-FR percentile interval, grouping repeated seeds before resampling."""
    use = [
        r
        for r in rows
        if (metric not in {"coverage", "false_abstention"} or r["answerable"])
        and (metric != "abstention" or not r["answerable"])
    ]
    field = "abstention" if metric == "false_abstention" else metric
    scores = defaultdict(lambda: defaultdict(list))
    products = {}
    for r in use:
        scores[r["intent"]][r["lang"]].append(r[field])
        products[r["intent"]] = r["product"]
    if not scores or unit not in {"intent", "product"}:
        raise ValueError("No eligible pairs or unknown resampling unit.")
    groups = defaultdict(list)
    values = {lang: [] for lang in LANGS}
    for intent, sides in scores.items():
        if not sides["en"] or len(sides["en"]) != len(sides["fr"]):
            raise ValueError(f"Incomplete EN/FR pair: {intent}")
        for lang in LANGS:
            values[lang].append(mean(sides[lang]))
        groups[intent if unit == "intent" else products[intent]].append(
            mean(sides["en"]) - mean(sides["fr"])
        )
    rng = random.Random(2026)
    buckets = list(groups.values())
    draws = sorted(
        mean(v for bucket in rng.choices(buckets, k=len(buckets)) for v in bucket)
        for _ in range(bootstrap)
    )
    en, fr = (mean(values[lang]) for lang in LANGS)
    return {
        "n_pairs": len(scores),
        "en": round(100 * en, 1),
        "fr": round(100 * fr, 1),
        "gap_pp": round(100 * (en - fr), 1),
        "ci95_pp": [
            round(100 * draws[int((bootstrap - 1) * q)], 1) for q in (0.025, 0.975)
        ],
    }


def freeze_choice(result):
    if (
        result["split"] != "dev"
        or not result["generate"]
        or result["config"]["retriever"] == "model-only"
    ):
        raise ValueError("Freeze a development RAG run evaluated on generated answers.")
    record = {
        k: result[k]
        for k in (
            "config",
            "bank",
            "manifest",
            "implementation",
            "model",
            "embedding",
            "id",
        )
    }
    path = (
        OUT
        / "freezes"
        / (sha(json.dumps(record, sort_keys=True).encode())[:16] + ".json")
    )
    write_json(path, record)
    return path


def held_out(path, seeds=(42,), *, include_model_only=True):
    record = json.loads(Path(path).read_text())
    if (
        record["bank"],
        record["manifest"],
        record["implementation"],
        record["model"],
        record["embedding"],
    ) != (
        sha(BANK.read_bytes()),
        sha(MANIFEST.read_bytes()),
        implementation_id(),
        FROZEN["model_sha256"],
        settings_for(record["config"]).embedding_model_name,
    ):
        raise ValueError(
            "The frozen data, model, or implementation has changed. Recheck development."
        )
    configs = [record["config"]]
    if include_model_only:
        configs.append({**record["config"], "retriever": "model-only"})
    return [
        run({**cfg, "seed": seed}, "test", generate=True)
        for seed in seeds
        for cfg in configs
    ]


def restore_pdfs():
    """Connected setup only. Publish each PDF locally only after checking its pinned checksum."""
    from urllib.request import urlopen

    PDFS.mkdir(parents=True, exist_ok=True)
    for ed in editions().values():
        path = PDFS / ed["filename"]
        if path.exists():
            if sha(path.read_bytes()) != ed["sha256"]:
                raise ValueError(f"Conflicting existing file: {path}")
            continue
        with urlopen(ed["pdf_url"], timeout=60) as response:
            data = response.read()
        if sha(data) != ed["sha256"]:
            raise ValueError(f"Checksum mismatch for {path.name}")
        with tempfile.NamedTemporaryFile(dir=PDFS, delete=False) as f:
            f.write(data)
        os.replace(f.name, path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--restore-pdfs",
        action="store_true",
        help="Fetch missing source PDFs from the manifest",
    )
    args = parser.parse_args()
    if args.restore_pdfs:
        restore_pdfs()
    print(
        f"Verified {check_sources(load_bank())} evidence anchors in {len(editions())} frozen editions."
    )
