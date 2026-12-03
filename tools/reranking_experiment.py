"""Paired development benchmark of RRF and the optional local BGE cross-encoder."""

import gzip
import json
from time import perf_counter

import pandas as pd

from tools import bilingual_study as study
from tools import model_chunking as grid
from veridossier.domain.search import SearchRequest
from veridossier.retrieval.service import HybridRetrievalService

MODEL = "BAAI/bge-reranker-v2-m3"
REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
WEIGHTS = "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286"
POOL = 50
RECORDED = study.ROOT / "evals" / "reranking"


def retrieval_row(pair, lang, hits, sources, elapsed):
    passages = [
        {
            "chunk": h.chunk_id,
            "text": h.passage_text,
            "page": h.page_number,
            "product": sources[h.document_id][0],
            "lang": sources[h.document_id][1],
            "rrf_rank": h.hybrid_rank,
            "bge_score": h.reranker_score,
        }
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
    return {
        "intent": pair["intent"],
        "product": pair["product"],
        "lang": lang,
        "question": pair["question"][lang],
        "answerable": pair["answerable"],
        "rank": rank,
        "status": "retrieval",
        "answer": "",
        "claims": [],
        "evidence": passages,
        "seconds": round(elapsed, 3),
    }


def run():
    dev = [p for p in study.load_bank() if p["split"] == "dev"]
    study.check_sources(dev)
    configs = [
        {
            **study.BASE,
            "reranker_candidate_pool_size": POOL,
            "reranker_enabled": enabled,
        }
        for enabled in (False, True)
    ]
    settings = [study.settings_for(cfg) for cfg in configs]
    if (
        study.model_digest(settings[1].reranker_model_path / "model.safetensors")
        != WEIGHTS
    ):
        raise ValueError("Prepare the pinned BGE model before running the comparison.")
    name, db, sources = grid.workspace(configs[0])
    services = [HybridRetrievalService(db, setting) for setting in settings]
    rows = [[], []]
    pools = []
    for pair in dev:
        for lang, question in pair["question"].items():
            request = SearchRequest(
                workspace_id=name, query=question, limit=study.BASE["k"]
            )
            start = perf_counter()
            candidates = services[0].rrf_candidates(request, pool_size=POOL)
            first_stage = perf_counter() - start
            pools.append(
                {
                    "intent": pair["intent"],
                    "lang": lang,
                    "chunks": [h.chunk_id for h in candidates],
                }
            )
            for service, selected in zip(services, rows, strict=True):
                start = perf_counter()
                hits = service.select_passages(request, candidates)
                selected.append(
                    retrieval_row(
                        pair, lang, hits, sources, first_stage + perf_counter() - start
                    )
                )
        print(f"Retrieved both languages for {pair['intent']}.", flush=True)
    runs = []
    for config, selected in zip(configs, rows, strict=True):
        retrieval = grid.save(grid.provenance(config, "dev", False), selected)
        print(
            f"Generating 20 answers (BGE enabled = {config['reranker_enabled']}).",
            flush=True,
        )
        run = grid.answers(config, retrieval, reuse=False)
        if any(row["status"] == "error" for row in run["rows"]):
            raise RuntimeError(
                f"Generation error in {run['id']}. Inspect the run before grading."
            )
        runs.append(run)
    sheet = study.blind_review(runs)
    record = {
        "model": MODEL,
        "revision": REVISION,
        "weights_sha256": WEIGHTS,
        "pools": pools,
        "runs": runs,
    }
    (sheet.parent / "trial.json.gz").write_bytes(
        gzip.compress(
            json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode(),
            mtime=0,
        )
    )
    print(f"Blind worksheet: {sheet}", flush=True)
    return sheet


def results(folder=RECORDED):
    record = json.loads(gzip.decompress((folder / "trial.json.gz").read_bytes()))
    runs = record["runs"]
    dev = {
        (p["intent"], lang): (question, p["answerable"])
        for p in study.load_bank()
        if p["split"] == "dev"
        for lang, question in p["question"].items()
    }
    pools = {(p["intent"], p["lang"]): p["chunks"] for p in record["pools"]}
    if (record["model"], record["revision"], record["weights_sha256"]) != (
        MODEL,
        REVISION,
        WEIGHTS,
    ):
        raise ValueError("Unexpected BGE model in the recorded comparison.")
    if (
        set(pools) != set(dev)
        or len(record["pools"]) != len(dev)
        or any(len(ids) != POOL or len(set(ids)) != POOL for ids in pools.values())
    ):
        raise ValueError(
            "The paired comparison requires one shared pool of 50 per question."
        )
    for run, enabled in zip(runs, [False, True], strict=True):
        config = {
            **study.BASE,
            "reranker_candidate_pool_size": POOL,
            "reranker_enabled": enabled,
        }
        observed = {
            (r["intent"], r["lang"]): (r["question"], r["answerable"])
            for r in run["rows"]
        }
        if (
            run["split"] != "dev"
            or not run["generate"]
            or run["config"] != config
            or run["bank"] != study.sha(study.BANK.read_bytes())
            or run["manifest"] != study.sha(study.MANIFEST.read_bytes())
            or run["model"] != study.FROZEN["model_sha256"]
            or observed != dev
            or len(run["rows"]) != len(dev)
        ):
            raise ValueError("The recorded run differs from the development design.")
        for row in run["rows"]:
            pool = pools[row["intent"], row["lang"]]
            hits = row["evidence"]
            if len(hits) != config["k"] or any(
                h["rrf_rank"] != pool.index(h["chunk"]) + 1 for h in hits
            ):
                raise ValueError("The saved evidence differs from the shared RRF pool.")
            if not enabled and [h["chunk"] for h in hits] != pool[: config["k"]]:
                raise ValueError("The control must use the first five RRF passages.")
    scored = study.score_review(folder / "chatgpt-ratings.csv", runs)
    table = []
    for run in runs:
        retrieval = study.retrieval_summary(run)
        for lang in study.LANGS:
            ratings = [r for r in scored[run["id"]] if r["lang"] == lang]
            answerable = [r for r in ratings if r["answerable"]]
            absent = [r for r in ratings if not r["answerable"]]
            complete = sum(r["coverage"] and r["language"] for r in answerable)
            abstained = sum(r["abstention"] for r in absent)
            table.append(
                {
                    "Ranking": "RRF + BGE"
                    if run["config"]["reranker_enabled"]
                    else "RRF",
                    "Language": lang.upper(),
                    "Recall@5": f"{retrieval[lang]['hits']}/{len(answerable)}",
                    "MRR@5": retrieval[lang]["mrr"],
                    "Complete in requested language": f"{complete}/{len(answerable)}",
                    "Correct abstentions": f"{abstained}/{len(absent)}",
                }
            )
    return pd.DataFrame(table).set_index(["Ranking", "Language"])


if __name__ == "__main__":
    run()
