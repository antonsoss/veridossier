"""Run VeriDossier's sanitized local evaluation suite."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pymongo import MongoClient
from pymongo.errors import PyMongoError

from veridossier.settings import get_settings


DEFAULT_API_BASE = "http://127.0.0.1:8000"
DEFAULT_QUESTIONS_PATH = Path(__file__).with_name("questions.jsonl")
DEFAULT_EXPECTED_EVIDENCE_PATH = Path(__file__).with_name("expected-evidence.jsonl")
DEFAULT_UNANSWERABLE_PATH = Path(__file__).with_name("unanswerable-questions.jsonl")
DEFAULT_REPORT_PATH = Path(__file__).with_name("results") / "evaluation-report.json"


def main() -> None:
    args = parse_args()
    questions = load_jsonl(args.questions)
    answerable = [question for question in questions if question.get("kind") == "answerable"]
    comparisons = [question for question in questions if question.get("kind") == "comparison"]
    expected_evidence = group_expected_evidence(load_jsonl(args.expected_evidence))
    unanswerable = load_jsonl(args.unanswerable_questions)

    report = run_evaluation(
        api_base=args.api_base.rstrip("/"),
        workspace_id=args.workspace_id,
        answerable=answerable,
        comparisons=comparisons,
        unanswerable=unanswerable,
        expected_evidence=expected_evidence,
        retain_query_text=args.retain_query_text,
    )
    report["created_at"] = datetime.now(UTC).isoformat()
    report["run_id"] = str(uuid4())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.store_mongodb:
        store_report(report)

    summary = report["summary"]
    print(f"Wrote sanitized evaluation report: {args.output}")
    print(f"Top-five retrieval accuracy: {summary['top_five_retrieval_accuracy']:.0%}")
    print(f"Citation validity: {summary['citation_validity']:.0%}")
    print(f"Exact-quote validity: {summary['exact_quote_validity']:.0%}")
    print(f"Abstention accuracy: {summary['abstention_accuracy']:.0%}")
    print(f"Typical total answer time: {summary['typical_total_response_time_ms']} ms")

    if args.fail_on_targets and not targets_met(summary):
        raise SystemExit(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--workspace-id", default="demo")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--expected-evidence", type=Path, default=DEFAULT_EXPECTED_EVIDENCE_PATH)
    parser.add_argument("--unanswerable-questions", type=Path, default=DEFAULT_UNANSWERABLE_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--retain-query-text", action="store_true")
    parser.add_argument("--no-store-mongodb", action="store_false", dest="store_mongodb")
    parser.add_argument("--fail-on-targets", action="store_true")
    parser.set_defaults(store_mongodb=True)
    return parser.parse_args()


def run_evaluation(
    *,
    api_base: str,
    workspace_id: str,
    answerable: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    unanswerable: list[dict[str, Any]],
    expected_evidence: dict[str, list[dict[str, Any]]],
    retain_query_text: bool,
) -> dict[str, Any]:
    metrics = {
        "retrieval_hits": 0,
        "retrieval_total": 0,
        "citation_valid": 0,
        "citation_total": 0,
        "exact_quote_valid": 0,
        "exact_quote_total": 0,
        "abstention_hits": 0,
        "abstention_total": 0,
        "retrieval_latency_ms": [],
        "generation_latency_ms": [],
        "total_response_time_ms": [],
    }

    cases: list[dict[str, Any]] = []
    for question in answerable:
        cases.append(
            evaluate_answerable_question(
                api_base=api_base,
                workspace_id=workspace_id,
                question=question,
                expected_records=expected_evidence.get(question["id"], []),
                retain_query_text=retain_query_text,
                metrics=metrics,
            )
        )

    for question in comparisons:
        cases.append(
            evaluate_comparison_question(
                api_base=api_base,
                workspace_id=workspace_id,
                question=question,
                retain_query_text=retain_query_text,
                metrics=metrics,
            )
        )

    for question in unanswerable:
        cases.append(
            evaluate_unanswerable_question(
                api_base=api_base,
                workspace_id=workspace_id,
                question=question,
                retain_query_text=retain_query_text,
                metrics=metrics,
            )
        )

    privacy_status = api_get(api_base, "/api/system/status")

    return {
        "workspace_id": workspace_id,
        "query_text_retained": retain_query_text,
        "privacy_status": sanitize_privacy_status(privacy_status),
        "summary": build_summary(metrics),
        "cases": cases,
    }


def evaluate_answerable_question(
    *,
    api_base: str,
    workspace_id: str,
    question: dict[str, Any],
    expected_records: list[dict[str, Any]],
    retain_query_text: bool,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    agency_filters = question.get("agency_filters") or [question["agency"]]
    search_payload = {
        "workspace_id": workspace_id,
        "query": question["question"],
        "agency_filters": agency_filters,
        "document_ids": question.get("document_ids", []),
        "limit": 5,
    }
    search_body, retrieval_latency_ms = timed_api_post(api_base, "/api/search", search_payload)
    results = search_body.get("results", [])
    retrieval_hit = any(expected_match(result, expected_records) for result in results[:5])
    metrics["retrieval_total"] += 1
    metrics["retrieval_hits"] += int(retrieval_hit)
    metrics["retrieval_latency_ms"].append(retrieval_latency_ms)

    answer_body, total_latency_ms = timed_api_post(
        api_base,
        "/api/questions",
        {
            "workspace_id": workspace_id,
            "question": question["question"],
            "agency_filters": agency_filters,
            "document_ids": question.get("document_ids", []),
            "limit": question.get("limit", 6),
        },
    )
    record_answer_metrics(metrics, answer_body, total_latency_ms)
    citation_report = validate_claims(api_base, workspace_id, answer_body.get("claims", []))
    record_citation_metrics(metrics, citation_report)

    return sanitize_case(
        {
            "id": question["id"],
            "kind": "answerable",
            "retrieval_hit_top_five": retrieval_hit,
            "answer_status": answer_body.get("status"),
            "citation_count": len(answer_body.get("claims", [])),
            "citations_valid": citation_report["all_valid"],
            "exact_quotes_valid": citation_report["all_exact"],
            "latency_ms": answer_body.get("timings_ms", {}),
        },
        question_text=question["question"],
        retain_query_text=retain_query_text,
    )


def evaluate_comparison_question(
    *,
    api_base: str,
    workspace_id: str,
    question: dict[str, Any],
    retain_query_text: bool,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    response_body, total_latency_ms = timed_api_post(
        api_base,
        "/api/comparisons",
        {
            "workspace_id": workspace_id,
            "question": question["question"],
            "agencies": question["agencies"],
            "document_ids": question.get("document_ids", []),
            "limit": question.get("limit", 6),
        },
    )
    agency_rows = []
    for row in response_body.get("agencies", []):
        citation_report = validate_claims(api_base, workspace_id, row.get("citations", []))
        record_citation_metrics(metrics, citation_report)
        agency_rows.append(
            {
                "agency": row.get("agency"),
                "status": row.get("status"),
                "citation_count": len(row.get("citations", [])),
                "citations_valid": citation_report["all_valid"],
                "exact_quotes_valid": citation_report["all_exact"],
            }
        )
    metrics["total_response_time_ms"].append(total_latency_ms)

    return sanitize_case(
        {
            "id": question["id"],
            "kind": "comparison",
            "agencies": agency_rows,
            "total_latency_ms": total_latency_ms,
        },
        question_text=question["question"],
        retain_query_text=retain_query_text,
    )


def evaluate_unanswerable_question(
    *,
    api_base: str,
    workspace_id: str,
    question: dict[str, Any],
    retain_query_text: bool,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    response_body, total_latency_ms = timed_api_post(
        api_base,
        "/api/questions",
        {
            "workspace_id": workspace_id,
            "question": question["question"],
            "agency_filters": question.get("agency_filters", []),
            "document_ids": question.get("document_ids", []),
            "limit": question.get("limit", 6),
        },
    )
    record_answer_metrics(metrics, response_body, total_latency_ms)
    abstained = response_body.get("status") == "insufficient_evidence"
    metrics["abstention_total"] += 1
    metrics["abstention_hits"] += int(abstained)

    return sanitize_case(
        {
            "id": question["id"],
            "kind": "unanswerable",
            "answer_status": response_body.get("status"),
            "abstained": abstained,
            "latency_ms": response_body.get("timings_ms", {}),
        },
        question_text=question["question"],
        retain_query_text=retain_query_text,
    )


def validate_claims(api_base: str, workspace_id: str, claims: list[dict[str, Any]]) -> dict[str, Any]:
    if not claims:
        return {"checked": 0, "valid": 0, "exact": 0, "all_valid": True, "all_exact": True}

    valid = 0
    exact = 0
    for claim in claims:
        try:
            evidence = api_get(api_base, f"/api/evidence/{claim['chunk_id']}?workspace_id={workspace_id}")
        except SystemExit:
            continue
        quote = claim.get("quote", "")
        chunk_valid = evidence.get("workspace_id") == workspace_id and bool(evidence.get("page_number"))
        quote_exact = bool(quote and quote in evidence.get("passage_text", ""))
        valid += int(chunk_valid and quote_exact)
        exact += int(quote_exact)

    checked = len(claims)
    return {
        "checked": checked,
        "valid": valid,
        "exact": exact,
        "all_valid": valid == checked,
        "all_exact": exact == checked,
    }


def record_answer_metrics(metrics: dict[str, Any], answer_body: dict[str, Any], total_latency_ms: int) -> None:
    timings = answer_body.get("timings_ms", {})
    if "retrieval_ms" in timings:
        metrics["retrieval_latency_ms"].append(timings["retrieval_ms"])
    if "generation_ms" in timings:
        metrics["generation_latency_ms"].append(timings["generation_ms"])
    metrics["total_response_time_ms"].append(timings.get("total_ms", total_latency_ms))


def record_citation_metrics(metrics: dict[str, Any], citation_report: dict[str, Any]) -> None:
    metrics["citation_total"] += citation_report["checked"]
    metrics["citation_valid"] += citation_report["valid"]
    metrics["exact_quote_total"] += citation_report["checked"]
    metrics["exact_quote_valid"] += citation_report["exact"]


def build_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "top_five_retrieval_accuracy": ratio(metrics["retrieval_hits"], metrics["retrieval_total"]),
        "citation_validity": ratio(metrics["citation_valid"], metrics["citation_total"]),
        "exact_quote_validity": ratio(metrics["exact_quote_valid"], metrics["exact_quote_total"]),
        "abstention_accuracy": ratio(metrics["abstention_hits"], metrics["abstention_total"]),
        "typical_retrieval_latency_ms": percentile(metrics["retrieval_latency_ms"], 0.5),
        "typical_generation_latency_ms": percentile(metrics["generation_latency_ms"], 0.5),
        "typical_total_response_time_ms": percentile(metrics["total_response_time_ms"], 0.5),
        "counts": {
            "retrieval": metrics["retrieval_total"],
            "citations": metrics["citation_total"],
            "unanswerable": metrics["abstention_total"],
        },
    }


def targets_met(summary: dict[str, Any]) -> bool:
    return (
        summary["top_five_retrieval_accuracy"] >= 0.80
        and summary["citation_validity"] >= 0.90
        and summary["abstention_accuracy"] >= 0.80
        and summary["typical_total_response_time_ms"] < 30_000
    )


def expected_match(result: dict[str, Any], expected_records: list[dict[str, Any]]) -> bool:
    for expected in expected_records:
        if expected.get("expected_status", "supported") != "supported":
            continue
        if result.get("agency") != expected.get("agency"):
            continue
        if result.get("document_title") != expected.get("document_title"):
            continue
        if result.get("page_number") != expected.get("page_number"):
            continue
        return True
    return False


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            records.append(json.loads(stripped))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{line_number} is not valid JSON.") from exc
    return records


def group_expected_evidence(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["question_id"]].append(record)
    return dict(grouped)


def timed_api_post(api_base: str, path: str, payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
    started_at = perf_counter()
    response = api_post(api_base, path, payload)
    return response, elapsed_ms(started_at)


def api_post(api_base: str, path: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = Request(
        f"{api_base}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return open_json(request)


def api_get(api_base: str, path: str) -> dict[str, Any]:
    return open_json(Request(f"{api_base}{path}", method="GET"))


def open_json(request: Request) -> dict[str, Any]:
    try:
        with urlopen(request, timeout=240) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8")
        raise SystemExit(f"{request.full_url} returned {exc.code}: {detail}") from exc
    except URLError as exc:
        raise SystemExit(f"Could not call {request.full_url}: {exc}") from exc


def sanitize_case(
    record: dict[str, Any],
    *,
    question_text: str,
    retain_query_text: bool,
) -> dict[str, Any]:
    if retain_query_text:
        record["question"] = question_text
    return record


def sanitize_privacy_status(status: dict[str, Any]) -> dict[str, Any]:
    return {
        "privacy_status": status.get("privacy_status"),
        "zero_egress": status.get("zero_egress"),
        "loopback_only": status.get("loopback_only"),
        "mongodb_loopback": status.get("mongodb_loopback"),
        "runtime_downloads_disabled": status.get("runtime_downloads_disabled"),
        "query_retention": status.get("query_retention"),
        "assets_local": status.get("assets_local"),
        "embedding_model": status.get("embedding_model"),
        "generation_model": status.get("generation_model"),
        "model_checksums_recorded": status.get("model_checksums_recorded"),
        "document_hashes_recorded": status.get("document_hashes_recorded"),
    }


def store_report(report: dict[str, Any]) -> None:
    settings = get_settings()
    try:
        client = MongoClient(
            settings.mongodb_uri,
            serverSelectionTimeoutMS=settings.mongodb_timeout_ms,
        )
        client[settings.mongodb_database].evaluation_runs.insert_one(report)
    except PyMongoError as exc:
        raise SystemExit(f"Could not store evaluation report in MongoDB: {exc}") from exc
    finally:
        try:
            client.close()
        except UnboundLocalError:
            pass


def ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def percentile(values: list[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(round((len(ordered) - 1) * fraction), len(ordered) - 1)
    return int(ordered[index])


def elapsed_ms(started_at: float) -> int:
    return round((perf_counter() - started_at) * 1_000)


if __name__ == "__main__":
    main()
