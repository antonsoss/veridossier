"""Run the Day 3 top-five retrieval smoke evaluation against the local API."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_QUESTIONS_PATH = Path(__file__).with_name("day3_retrieval_questions.json")


def main() -> None:
    args = parse_args()
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    hits = 0

    for question in questions:
        results = search(
            endpoint=args.endpoint,
            payload={
                "workspace_id": args.workspace_id,
                "query": question["question"],
                "agency_filters": [question["expected_agency"]],
                "document_ids": [],
                "limit": 5,
            },
        )
        matched = any(
            result["document_title"] == question["expected_document_title"]
            and result["page_number"] == question["expected_page"]
            for result in results[:5]
        )
        hits += int(matched)
        status = "PASS" if matched else "MISS"
        print(f"{status} {question['id']} page {question['expected_page']}: {question['question']}")

    hit_rate = hits / len(questions) if questions else 0
    print(f"Top-5 supporting-page hit rate: {hit_rate:.0%} ({hits}/{len(questions)})")
    raise SystemExit(0 if hit_rate >= 0.80 else 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/api/search")
    parser.add_argument("--workspace-id", default="demo")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    return parser.parse_args()


def search(*, endpoint: str, payload: dict) -> list[dict]:
    request = Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=120) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError) as exc:
        raise SystemExit(f"Could not call {endpoint}: {exc}") from exc

    return body.get("results", [])


if __name__ == "__main__":
    main()
