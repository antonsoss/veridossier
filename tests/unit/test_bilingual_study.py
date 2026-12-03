"""Regression checks for the matched intent bank and the bilingual score denominators."""

import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import bilingual_study as study


def test_holdout_excludes_every_pilot_product():
    import json

    pilot = [
        json.loads(line)
        for line in (study.ROOT / "evals/generation-pilot.jsonl")
        .read_text()
        .splitlines()
    ]
    exposed = {p["source_pdf"].split("_")[0] for p in pilot}
    bank = study.load_bank()
    assert not exposed.intersection(p["product"] for p in bank if p["split"] == "test")
    assert Counter((p["split"], p["answerable"]) for p in bank) == {
        ("dev", True): 6,
        ("dev", False): 4,
        ("test", True): 19,
        ("test", False): 11,
    }


def test_coverage_pairs_translations_and_keeps_seed_repeats_together():
    rows = [
        {
            "intent": "a",
            "product": "01",
            "lang": lang,
            "answerable": True,
            "coverage": correct,
        }
        for lang, correct in (("en", True), ("fr", False), ("en", True), ("fr", True))
    ]
    rows += [
        {
            "intent": "b",
            "product": "02",
            "lang": lang,
            "answerable": False,
            "coverage": False,
        }
        for lang in study.LANGS
    ]
    metric = study.paired_metric(rows, "coverage")
    assert (metric["en"], metric["fr"], metric["gap_pp"], metric["n_pairs"]) == (
        100,
        50,
        50,
        1,
    )
    assert metric["ci95_pp"] == [50, 50]
    with pytest.raises(ValueError, match="Incomplete"):
        study.paired_metric(rows[1:], "coverage")


def test_blind_review_keeps_errors_and_rejects_unrated_answers(tmp_path, monkeypatch):
    import csv
    import json

    monkeypatch.setattr(study, "OUT", tmp_path)
    pair = study.load_bank()[0]
    passage = {"chunk": "c", "product": pair["product"], "lang": "fr", "page": 1, "text": "source"}
    rows = [
        {
            "intent": pair["intent"],
            "product": pair["product"],
            "answerable": True,
            "lang": lang,
            "question": pair["question"][lang],
            "status": "error" if lang == "en" else "answered",
            "answer": "",
            "claims": [],
            "evidence": [{**passage, "bge_score": 2.1, "rrf_rank": 9}],
        }
        for lang in study.LANGS
    ]
    runs = [
        {
            "id": "run",
            "generate": True,
            "bank": study.sha(study.BANK.read_bytes()),
            "manifest": study.sha(study.MANIFEST.read_bytes()),
            "split": "dev",
            "rows": rows,
        }
    ]
    sheet = study.blind_review(runs)
    with pytest.raises(ValueError, match="Finish rating"):
        study.score_review(sheet, runs)
    with sheet.open(encoding="utf-8-sig") as f:
        ratings = list(csv.DictReader(f))
    for r in ratings:
        assert json.loads(r["passages"]) == [passage]
        r.update(
            response_kind="answer",
            all_facts="1",
            unsupported_claim="0",
            language_ok="1",
        )
    with sheet.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(ratings[0]))
        writer.writeheader()
        writer.writerows(ratings)
    assert study.blind_review(runs) == sheet
    result = study.score_review(sheet, runs)["run"]
    assert study.paired_metric(result, "coverage")["gap_pp"] == -100
    assert study.paired_metric(result, "error")["gap_pp"] == 100


def test_product_scope_uses_query_brand_and_language_only():
    sources = {"a": ("04", "en"), "b": ("04", "fr"), "c": ("01", "fr")}
    question = "Quel était l’âge moyen dans l’essai sur NARCAN ?"
    assert study.document_scope(question, sources, "product-language") == ["b"]
    assert study.document_scope(question, sources, "product") == ["a", "b"]
    assert (
        study.document_scope(
            "Which trial included both NARCAN and ELIQUIS?", sources, "product"
        )
        == []
    )
    assert study.document_scope("What was the mean age?", sources, "product") == []
