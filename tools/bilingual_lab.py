"""Notebook tables and run selection for the bilingual settings lab."""

import json
from collections import Counter
from statistics import median

import pandas as pd

from tools import bilingual_study as study

SEARCH_SCOPES = {
    "all": "All monographs",
    "product": "Named drug, both languages",
    "product-language": "Named drug, question language",
}
RETRIEVERS = {
    "hybrid": "Hybrid",
    "bm25": "BM25",
    "model-only": "Model without retrieval",
}


def setting_label(config):
    """Name a setting by what changed from the baseline."""
    labels = {
        "model": config.get("model", "Qwen3-1.7B"),
        "chunking": "Sentence chunks"
        if config.get("chunking") == "sentence"
        else "Fixed chunks",
        "retriever": RETRIEVERS[config["retriever"]],
        "scope": SEARCH_SCOPES[config["scope"]],
        "chunk": f"{config['chunk']}-token chunks",
        "overlap": f"{config['overlap']}-token overlap",
        "k": f"Top {config['k']} passages",
        "temperature": f"Temperature {config['temperature']:g}",
        "context": f"{config['context']:,}-token context window",
        "output": f"{config['output']}-token output limit",
        "seed": f"Seed {config['seed']}",
    }
    changes = [
        labels.get(key, f"{key} = {value}")
        for key, value in config.items()
        if value != study.BASE.get(key)
    ]
    return ", ".join(changes) or "Baseline"


def measured(config, *, generate, reuse=True):
    """Reuse only a matching development run, including its data, code and models."""
    if reuse:
        settings = study.settings_for(config)
        expected = {
            "split": "dev",
            "generate": generate,
            "config": config,
            "bank": study.sha(study.BANK.read_bytes()),
            "manifest": study.sha(study.MANIFEST.read_bytes()),
            "implementation": study.implementation_id(),
            "embedding": settings.embedding_model_name,
            "model": study.model_digest(settings.generation_model_path)
            if generate
            else None,
        }
        for path in sorted((study.OUT / "runs").glob("*.json"), reverse=True):
            saved = json.loads(path.read_text())
            if all(saved.get(k) == v for k, v in expected.items()):
                return saved
    return study.run(config, generate=generate)


def preliminary_results(runs):
    """Use the unblinded review only for the exact runs and benchmark it rated."""
    path = study.OUT / "development-first-pass.json"
    report = json.loads(path.read_text()) if path.is_file() else {}
    entries = {}
    if (report.get("bank_sha256"), report.get("manifest_sha256")) == (
        study.sha(study.BANK.read_bytes()),
        study.sha(study.MANIFEST.read_bytes()),
    ):
        entries = {entry["id"]: entry for entry in report["runs"]}

    results = []
    for run in runs:
        item = {"Setting": setting_label(run["config"])}
        results.append(item)
        if run["id"] not in entries:
            item["Review"] = "Pending"
            continue
        ratings = {(r["intent"], r["lang"]): r for r in entries[run["id"]]["ratings"]}
        counts = Counter()
        outcomes = []
        for row in run["rows"]:
            rating = ratings[row["intent"], row["lang"]]
            field = (
                "complete_and_corpus_supported"
                if row["answerable"]
                else "correct_abstention"
            )
            correct = row["status"] != "error" and rating[field]
            counts[row["lang"], row["answerable"]] += correct
            outcomes.append({**row, "task_accuracy": correct})
        stats = study.paired_metric(outcomes, "task_accuracy")
        for lang in study.LANGS:
            side = lang.upper()
            item[f"{side} complete answers"] = counts[lang, True]
            item[f"{side} correct abstentions"] = counts[lang, False]
            item[f"{side} task accuracy (%)"] = stats[lang]
        item["EN−FR (pp)"] = stats["gap_pp"]
        item["95% CI for gap (pp)"] = stats["ci95_pp"]
    columns = [
        "EN task accuracy (%)",
        "FR task accuracy (%)",
        "EN−FR (pp)",
        "95% CI for gap (pp)",
        "EN complete answers",
        "FR complete answers",
        "EN correct abstentions",
        "FR correct abstentions",
    ]
    frame = pd.DataFrame(results).set_index("Setting")
    return frame.reindex(columns=columns + (["Review"] if "Review" in frame else []))


def retrieval_results(runs):
    rows = []
    for run in runs:
        stats = study.retrieval_summary(run)
        result = {"Setting": setting_label(run["config"])}
        for lang in study.LANGS:
            s = stats[lang]
            result[f"{lang.upper()} page recall@k"] = f"{s['hits']}/{s['n']}"
            result[f"{lang.upper()} MRR@k"] = s["mrr"]
        result["Recall gap (pp)"] = stats["delta_pp"]
        rows.append(result)
    return pd.DataFrame(rows).set_index("Setting")


def decision_tables(runs, scored=None):
    matrices, metrics = [], []
    statuses = {
        "answered": "answer",
        "insufficient_evidence": "abstain",
        "error": "error",
    }

    def percent(n, d):
        return 100 * n / d if d else float("nan")

    for run in runs:
        setting = setting_label(run["config"])
        if scored is None and run["config"]["retriever"] == "model-only":
            continue  # Free-text control decisions require a review.
        rows = run["rows"] if scored is None else scored[run["id"]]
        counts = Counter()
        for row in rows:
            if scored is None:
                decision = statuses[row["status"]]
            elif row["error"]:
                decision = "error"
            else:
                decision = "abstain" if row["abstention"] else "answer"
            counts[row["lang"], row["answerable"], decision] += 1
        for lang in study.LANGS:
            tp, fn, pos_errors = (
                counts[lang, True, d] for d in ("answer", "abstain", "error")
            )
            fp, tn, neg_errors = (
                counts[lang, False, d] for d in ("answer", "abstain", "error")
            )
            matrices.extend(
                [
                    (setting, lang, "Answerable", tp, fn, pos_errors),
                    (setting, lang, "Unanswerable", fp, tn, neg_errors),
                ]
            )
            n = tp + fn + fp + tn + pos_errors + neg_errors
            seconds = pd.Series(
                [r["seconds"] for r in run["rows"] if r["lang"] == lang], dtype=float
            )
            metrics.append(
                (
                    setting,
                    lang,
                    n,
                    percent(tp + tn, n),
                    percent(tp, tp + fp),
                    percent(tp, tp + fn),
                    percent(2 * tp, 2 * tp + fp + fn),
                    seconds.median(),
                    seconds.quantile(0.95),
                )
            )
    matrix = pd.DataFrame(
        matrices,
        columns=[
            "Setting",
            "Language",
            "Expected result",
            "Answer",
            "Abstain",
            "Error",
        ],
    )
    scores = pd.DataFrame(
        metrics,
        columns=[
            "Setting",
            "Language",
            "Questions",
            "Decision accuracy (%)",
            "Precision (%)",
            "Recall (%)",
            "F1 (%)",
            "Median time (s)",
            "95th percentile time (s)",
        ],
    )
    return (
        matrix.set_index(["Setting", "Language", "Expected result"]),
        scores.set_index(["Setting", "Language"]).round(1).fillna("—"),
    )


def reviewed_results(runs, sheet):
    scored = study.score_review(sheet, runs)
    table = []
    for run in runs:
        rows = scored[run["id"]]
        for row in rows:
            answered = not row["abstention"] and not row["error"]
            row["decision_accuracy"] = (
                answered if row["answerable"] else row["abstention"]
            )
            row["task_accuracy"] = (
                row["coverage"] if row["answerable"] else row["abstention"]
            )
        for metric in (
            "decision_accuracy",
            "task_accuracy",
            "coverage",
            "abstention",
            "false_abstention",
            "unsupported",
            "language",
            "error",
        ):
            stats = study.paired_metric(rows, metric)
            stats["product interval (pp)"] = study.paired_metric(
                rows, metric, unit="product"
            )["ci95_pp"]
            table.append(
                {
                    "run": run["id"],
                    "setting": setting_label(run["config"]),
                    "metric": metric,
                    **stats,
                }
            )
    return pd.DataFrame(table), *decision_tables(runs, scored)


def review_table(scores):
    """Show the worksheet scores with the terms used in the notebook."""
    metric_names = {
        "task_accuracy": "Task accuracy",
        "decision_accuracy": "Decision accuracy",
        "coverage": "Coverage of answerable questions",
        "abstention": "Correct abstentions",
        "false_abstention": "Abstentions on answerable questions",
        "unsupported": "Responses with unsupported claims",
        "language": "Responses in the requested language",
        "error": "Run errors",
    }
    return (
        scores.replace({"metric": metric_names})
        .rename(
            columns={
                "run": "Run ID",
                "setting": "Setting",
                "metric": "Metric",
                "n_pairs": "Question pairs",
                "en": "English (%)",
                "fr": "French (%)",
                "gap_pp": "EN−FR (pp)",
                "ci95_pp": "95% CI by question (pp)",
                "product interval (pp)": "95% CI by drug (pp)",
            }
        )
        .set_index(["Setting", "Metric"])
    )


def recorded_held_out(folder):
    """Load the saved test runs and check both against the pre-test freeze."""
    frozen = json.loads((folder / "frozen.json").read_text())
    expected = {
        (p["intent"], lang, question, p["answerable"])
        for p in study.load_bank()
        if p["split"] == "test"
        for lang, question in p["question"].items()
    }
    if frozen["bank"] != study.sha(study.BANK.read_bytes()):
        raise ValueError("The question bank differs from the held-out freeze.")
    runs = []
    for filename, mode in (("rag.json", "hybrid"), ("qwen-only.json", "model-only")):
        run = json.loads((folder / filename).read_text())
        observed = {
            (r["intent"], r["lang"], r["question"], r["answerable"])
            for r in run["rows"]
        }
        if (
            run["split"] != "test"
            or not run["generate"]
            or run["config"] != {**frozen["config"], "retriever": mode}
            or any(
                run[k] != frozen[k]
                for k in ("bank", "manifest", "model", "embedding", "implementation")
            )
            or len(run["rows"]) != len(expected)
            or observed != expected
        ):
            raise ValueError(f"{filename} differs from the held-out design.")
        runs.append(run)
    return runs


def held_out_scoring_runs(runs):
    """Keep empty model outputs in the denominators as failures, like execution errors."""
    return [
        {
            **run,
            "rows": [
                row
                if row["answer"].strip() or row["status"] == "error"
                else {**row, "status": "error"}
                for row in run["rows"]
            ],
        }
        for run in runs
    ]


def held_out_summary(runs, sheet):
    """Compare the two systems on paired translations using the frozen grading rubric."""
    scored = study.score_review(sheet, held_out_scoring_runs(runs))
    table = []
    for run in runs:
        rows = scored[run["id"]]
        for row in rows:
            row["coverage_in_language"] = row["coverage"] and row["language"]
        for metric, label in (
            ("coverage", "Complete, supported answers"),
            ("coverage_in_language", "Complete answers in the requested language"),
            ("abstention", "Correct abstentions"),
        ):
            subset = [r for r in rows if r["answerable"] == (metric != "abstention")]
            stats = study.paired_metric(subset, metric)
            record = {
                "System": "Qwen only"
                if run["config"]["retriever"] == "model-only"
                else "RAG",
                "Measure": label,
            }
            for lang, column in (("en", "English"), ("fr", "French")):
                values = [r[metric] for r in subset if r["lang"] == lang]
                record[column] = f"{sum(values)}/{len(values)}"
            low, high = stats["ci95_pp"]
            record["EN−FR (pp)"] = stats["gap_pp"]
            record["Paired 95% CI (pp)"] = f"[{low:.1f}, {high:.1f}]"
            table.append(record)
    return pd.DataFrame(table).set_index(["System", "Measure"])


def rank_settings(runs, scores):
    reference_id = next(run["id"] for run in runs if run["config"] == study.BASE)
    reference = scores[scores.run == reference_id].set_index("metric")
    ranked = []
    for index, run in enumerate(runs):
        if run["config"]["retriever"] == "model-only":
            continue
        metrics = scores[scores.run == run["id"]].set_index("metric")
        eligible = all(
            metrics.loc["coverage", l] >= reference.loc["coverage", l]
            and metrics.loc["abstention", l] >= reference.loc["abstention", l]
            and metrics.loc["unsupported", l] <= reference.loc["unsupported", l]
            and metrics.loc["error", l] <= reference.loc["error", l]
            for l in study.LANGS
        )
        coverage = metrics.loc["coverage"]
        ranked.append(
            {
                "index": index,
                "setting": setting_label(run["config"]),
                "eligible": eligible,
                "lower coverage": min(coverage.en, coverage.fr),
                "absolute gap": abs(coverage.gap_pp),
                "median seconds": median(row["seconds"] for row in run["rows"]),
            }
        )
    ranked_settings = pd.DataFrame(ranked).sort_values(
        ["eligible", "lower coverage", "absolute gap", "median seconds"],
        ascending=[False, False, True, True],
    )
    return ranked_settings.rename(
        columns={
            "index": "Setting index",
            "setting": "Setting",
            "eligible": "Meets baseline criteria",
            "lower coverage": "Lower EN or FR coverage (%)",
            "absolute gap": "Absolute coverage gap (pp)",
            "median seconds": "Median time (s)",
        }
    )


def comparison_summary(runs, worksheet):
    """Report the counts behind each language's development accuracy."""
    scored = study.score_review(worksheet, runs)
    table = []
    for run in runs:
        rows = scored[run["id"]]
        result = {
            "Model": run["config"].get("model", "Qwen3-1.7B"),
            "Chunks": run["config"].get("chunking", "fixed"),
        }
        for row in rows:
            row["task_accuracy"] = (
                row["coverage"] if row["answerable"] else row["abstention"]
            )
        for lang in study.LANGS:
            positive = [r for r in rows if r["lang"] == lang and r["answerable"]]
            negative = [r for r in rows if r["lang"] == lang and not r["answerable"]]
            result[f"{lang.upper()} complete"] = (
                f"{sum(r['coverage'] for r in positive)}/{len(positive)}"
            )
            result[f"{lang.upper()} correct abstentions"] = (
                f"{sum(r['abstention'] for r in negative)}/{len(negative)}"
            )
        stats = study.paired_metric(rows, "task_accuracy")
        result.update(
            {
                "EN accuracy (%)": stats["en"],
                "FR accuracy (%)": stats["fr"],
                "EN−FR (pp)": stats["gap_pp"],
                "95% CI (pp)": stats["ci95_pp"],
            }
        )
        table.append(result)
    return pd.DataFrame(table).set_index(["Model", "Chunks"])


def prompt_comparison(trial):
    """Compare the recorded baseline and verified-passage prompts on the same questions."""
    review = study.ROOT / "evals/model-chunking-review"
    records = pd.read_csv(review / "runs.csv")
    baseline = records.loc[
        (records.model == "Qwen3-1.7B") & (records.chunking == "fixed")
    ].iloc[0]
    if (
        trial["bank_sha256"] != baseline.bank_sha256
        or trial["model_sha256"] != baseline.model_sha256
    ):
        raise ValueError(
            "The baseline and prompt trial must use the same question bank and model."
        )
    key = json.loads((review / "key.json").read_text())
    ratings = pd.read_csv(review / "ai-ratings.csv").set_index("review_id")
    items = {(i["intent"], i["language"]): i["answerable"] for i in trial["inputs"]}
    trials = {"Normal search · current prompt": {}}
    for rid, (run, intent, lang) in key.items():
        if run == baseline.run and (intent, lang) in items:
            r = ratings.loc[rid]
            correct_answer = (
                r.response_kind == "answer"
                and r.all_facts == 1
                and r.unsupported_claim == 0
            )
            trials["Normal search · current prompt"][intent, lang] = (
                correct_answer if items[intent, lang] else r.response_kind == "abstain"
            )
    for row in trial["responses"]:
        group = f"Source supplied · {row['prompt'].lower()} prompt"
        trials.setdefault(group, {})[row["intent"], row["language"]] = row["review"][
            "displayed_correct"
        ]
    table = []
    for name, decisions in trials.items():
        if decisions.keys() != items.keys():
            raise ValueError(f"Incomplete paired results for {name}")
        counts = {"Condition": name}
        for lang in study.LANGS:
            for answerable, metric in (
                (True, "complete"),
                (False, "correct abstentions"),
            ):
                selected = [
                    decisions[k]
                    for k, flag in items.items()
                    if k[1] == lang and flag == answerable
                ]
                counts[f"{lang.upper()} {metric}"] = f"{sum(selected)}/{len(selected)}"
        table.append(counts)
    return pd.DataFrame(table).set_index("Condition")
