"""Run a reproducible bilingual feasibility pilot for local Qwen generation."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from time import perf_counter
from typing import Any

import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from veridossier.domain.evidence import EvidenceChunk
from veridossier.domain.questions import QuestionRequest
from veridossier.domain.search import SearchRequest, SearchResponse, SearchResult
from veridossier.evidence.validation import CitationValidationError, CitationValidator
from veridossier.generation.qwen import GeneratedAnswer, GenerationUnavailableError, LocalQwenGenerator
from veridossier.security.zero_egress import install_loopback_socket_guard, is_loopback_host
from veridossier.settings import Settings
from veridossier.storage.evidence import EvidenceNotFoundError


PROMPT_VERSION = "generation-pilot-v5-deterministic-structured-output"
WORKSPACE_ID = "generation-pilot"
DEFAULT_QUESTIONS = PROJECT_ROOT / "evals" / "generation-pilot.jsonl"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "qwen3-1.7b-q4_k_m.gguf"
DEFAULT_REPORT = PROJECT_ROOT / "evals" / "results" / "generation-pilot-report.json"
DEFAULT_FREEZE = PROJECT_ROOT / "config" / "generation-pilot.freeze.json"

ENGLISH_MARKERS = {"the", "and", "is", "for", "should", "must", "when", "what", "with", "of"}
FRENCH_MARKERS = {"le", "la", "les", "des", "est", "pour", "doit", "doivent", "quelle", "que", "avec"}


class PilotEvidenceStore:
    """In-memory authoritative evidence store for the generation-only pilot."""

    def __init__(self, chunks: list[EvidenceChunk]) -> None:
        self._chunks = {chunk.chunk_id: chunk for chunk in chunks}

    def get_chunk(self, *, chunk_id: str, workspace_id: str) -> EvidenceChunk:
        chunk = self._chunks.get(chunk_id)
        if chunk is None or chunk.workspace_id != workspace_id:
            raise EvidenceNotFoundError("Pilot evidence chunk not found.")
        return chunk


class PilotRetrievalService:
    """Return the case's fixed evidence packet without testing retrieval quality."""

    def __init__(self, cases: dict[str, dict[str, Any]]) -> None:
        self._cases = cases
        self._active_case_id: str | None = None

    def set_case(self, case_id: str) -> None:
        self._active_case_id = case_id

    def search(self, request: SearchRequest) -> SearchResponse:
        if self._active_case_id is None:
            raise RuntimeError("No pilot case is active.")
        case = self._cases[self._active_case_id]
        results = [
            SearchResult(
                chunk_id=chunk["chunk_id"],
                document_id=chunk["document_id"],
                document_title=chunk["document_title"],
                agency=chunk["agency"],
                language=chunk["language"],
                page_number=chunk["page_number"],
                passage_position=chunk["passage_position"],
                passage_text=chunk["passage_text"],
                semantic_rank=index,
                keyword_rank=index,
                hybrid_rank=index,
                hybrid_score=1 / index,
            )
            for index, chunk in enumerate(case["evidence"], start=1)
        ]
        return SearchResponse(workspace_id=request.workspace_id, query=request.query, results=results)


class RecordingCitationValidator:
    """Track the first validation result separately from extractive fallback."""

    def __init__(self, validator: CitationValidator) -> None:
        self._validator = validator
        self.calls = 0
        self.errors = 0

    def reset(self) -> None:
        self.calls = 0
        self.errors = 0

    def validate(self, **kwargs):
        self.calls += 1
        try:
            return self._validator.validate(**kwargs)
        except CitationValidationError:
            self.errors += 1
            raise


class MeteredOfflineQwenGenerator(LocalQwenGenerator):
    """Run llama.cpp with --offline and sample its peak RSS and sockets."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.last_peak_memory_bytes = 0
        self.last_non_loopback_connections: list[str] = []
        self.last_stdout = ""
        self.last_stderr = ""

    def _build_command(self, prompt: str, *, max_tokens: int | None = None) -> list[str]:
        command = super()._build_command(prompt, max_tokens=max_tokens)
        if "--offline" not in command:
            command.append("--offline")
        return command

    def _run(self, command: list[str]) -> subprocess.CompletedProcess[str]:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        child = psutil.Process(process.pid)
        peak_memory = 0
        non_loopback_connections: set[str] = set()
        started_at = perf_counter()
        while process.poll() is None:
            try:
                peak_memory = max(peak_memory, child.memory_info().rss)
                for connection in child.net_connections(kind="inet"):
                    if connection.raddr:
                        host = connection.raddr.ip
                        if not is_loopback_host(host):
                            non_loopback_connections.add(host)
            except psutil.Error:
                pass
            if perf_counter() - started_at > self._settings.generation_timeout_seconds:
                process.kill()
                process.communicate()
                raise GenerationUnavailableError("Local Qwen generation timed out during the pilot.")
            time.sleep(0.02)

        stdout, stderr = process.communicate()
        self.last_peak_memory_bytes = peak_memory
        self.last_non_loopback_connections = sorted(non_loopback_connections)
        self.last_stdout = stdout
        self.last_stderr = stderr
        completed = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip() or "Unknown llama.cpp error."
            raise GenerationUnavailableError(f"Local Qwen generation failed: {detail}")
        return completed


class RecordingGenerator:
    """Capture the parsed model response while retaining the production service path."""

    def __init__(self, generator: MeteredOfflineQwenGenerator) -> None:
        self._generator = generator
        self.last_answer: GeneratedAnswer | None = None
        self.last_error: str | None = None
        self.last_stdout = ""
        self.last_stderr = ""

    def reset(self) -> None:
        self.last_answer = None
        self.last_error = None

    def generate(self, prompt: str) -> GeneratedAnswer:
        try:
            self.last_answer = self._generator.generate(prompt)
            self.last_stdout = self._generator.last_stdout
            self.last_stderr = self._generator.last_stderr
            return self.last_answer
        except GenerationUnavailableError as exc:
            self.last_error = str(exc)
            self.last_stdout = self._generator.last_stdout
            self.last_stderr = self._generator.last_stderr
            raise


def main() -> None:
    args = parse_args()
    model_path = args.model.resolve()
    if not model_path.is_file():
        raise SystemExit(f"Qwen GGUF not found: {model_path}")

    cases = load_cases(args.questions)
    if args.case_id:
        if args.case_id not in cases:
            raise SystemExit(f"Unknown pilot case: {args.case_id}")
        cases = {args.case_id: cases[args.case_id]}
    model_sha256 = sha256_file(model_path)
    checksum_manifest = read_checksum_manifest(PROJECT_ROOT / "runtime_data" / "model_checksums.json")
    recorded_checksum = checksum_manifest.get("models", {}).get("ggml-org/Qwen3-1.7B-GGUF:Q4_K_M", {})
    recorded_sha256 = recorded_checksum.get("sha256") if isinstance(recorded_checksum, dict) else None
    if recorded_sha256 != model_sha256:
        raise SystemExit("The local Qwen checksum does not match runtime_data/model_checksums.json.")

    settings = Settings(
        generation_model_path=model_path,
        generation_model_auto_download=False,
        generation_grammar_path=PROJECT_ROOT / "config" / "generation-answer.gbnf",
        generation_max_evidence_passages=5,
        generation_max_tokens=512,
        generation_context_size=4_096,
        generation_temperature=0.2,
        generation_seed=args.seed,
        zero_egress=True,
        enforce_loopback_only=True,
        retain_query_text=False,
    )
    retrieval = PilotRetrievalService(cases)
    chunks = [chunk_from_dict(chunk) for case in cases.values() for chunk in case["evidence"]]
    validator = RecordingCitationValidator(CitationValidator(PilotEvidenceStore(chunks)))
    generator = MeteredOfflineQwenGenerator(settings)
    recording_generator = RecordingGenerator(generator)

    install_loopback_socket_guard()
    network_probe_blocked = probe_external_socket_is_blocked()
    results = []
    for case in cases.values():
        retrieval.set_case(case["id"])
        validator.reset()
        recording_generator.reset()
        service = build_question_service(retrieval, recording_generator, validator, settings)
        evidence = [chunk_from_dict(chunk) for chunk in case["evidence"]]
        quote_options = service._build_quote_options(case["question"], evidence)
        started_at = perf_counter()
        error = None
        response = None
        try:
            response = service.answer(
                QuestionRequest(
                    workspace_id=WORKSPACE_ID,
                    question=case["question"],
                    limit=5,
                )
            )
        except GenerationUnavailableError as exc:
            error = str(exc)
        total_ms = round((perf_counter() - started_at) * 1_000)
        raw_answer = recording_generator.last_answer
        raw_claims = raw_answer.claims if raw_answer else []
        selection_success = raw_selection_success(raw_claims, quote_options)
        quote_success = raw_quote_success(raw_claims, quote_options)
        response_status = response.status if response else "generation_error"
        answer_text = response.answer if response else ""
        raw_language_compliant = (
            language_compliant(raw_answer.answer, case["language"])
            if raw_answer and raw_answer.answer
            else None
        )
        result = {
            "id": case["id"],
            "language": case["language"],
            "answerable": case["answerable"],
            "json_valid": raw_answer is not None,
            "citation_selection_valid": selection_success,
            "raw_quote_valid": quote_success,
            "citation_validation_passed": validator.errors == 0 and bool(raw_claims),
            "raw_language_compliant": raw_language_compliant,
            "language_compliant": language_compliant(answer_text, case["language"]) if answer_text else None,
            "answer_normalized": bool(raw_answer and raw_answer.answer.strip() != answer_text),
            "supported_answer": case["answerable"] and response_status == "answered",
            "useful_abstention": not case["answerable"] and response_status == "insufficient_evidence",
            "fallback_used": validator.errors > 0 and response_status == "answered",
            "raw_model_answer": raw_answer.answer if raw_answer else None,
            "raw_model_claims": [claim.model_dump() for claim in raw_claims],
            "raw_model_stdout": recording_generator.last_stdout[-4_000:],
            "raw_model_stderr": recording_generator.last_stderr[-4_000:],
            "response_status": response_status,
            "validation_calls": validator.calls,
            "validation_errors": validator.errors,
            "total_latency_ms": total_ms,
            "generation_latency_ms": response.timings_ms.generation_ms if response else None,
            "peak_memory_mb": round(generator.last_peak_memory_bytes / (1024 * 1024), 2),
            "non_loopback_connections": generator.last_non_loopback_connections,
            "error": error,
        }
        results.append(result)
        print(
            f"{case['id']}: status={response_status} json={result['json_valid']} "
            f"citation={selection_success} quote={quote_success} "
            f"language={result['language_compliant']} total_ms={total_ms} "
            f"peak_mb={result['peak_memory_mb']}"
        )

    report = build_report(
        cases=list(cases.values()),
        results=results,
        model_path=model_path,
        model_sha256=model_sha256,
        settings=settings,
        network_probe_blocked=network_probe_blocked,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.freeze_config and report["summary"]["pilot_gate_passed"]:
        freeze = build_freeze_config(args.questions, model_path, model_sha256, settings)
        args.freeze_config.parent.mkdir(parents=True, exist_ok=True)
        args.freeze_config.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
        print(f"Wrote frozen configuration: {args.freeze_config}")
    elif args.freeze_config:
        print("Pilot gate failed; frozen configuration was not written.")
    print(f"Wrote pilot report: {args.report}")
    print_summary(report)
    raise SystemExit(0 if report["summary"]["pilot_gate_passed"] else 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--freeze-config", type=Path, default=None)
    parser.add_argument("--case-id", help="Run one case for focused pilot debugging.")
    parser.add_argument("--seed", type=int, default=42, help="llama.cpp RNG seed for reproducible generation.")
    return parser.parse_args()


def load_cases(path: Path) -> dict[str, dict[str, Any]]:
    cases: dict[str, dict[str, Any]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        case = json.loads(line)
        if case["id"] in cases:
            raise SystemExit(f"Duplicate pilot case id on line {line_number}: {case['id']}")
        cases[case["id"]] = case
    if not cases:
        raise SystemExit(f"No pilot cases found in {path}.")
    return cases


def chunk_from_dict(value: dict[str, Any]) -> EvidenceChunk:
    return EvidenceChunk(workspace_id=WORKSPACE_ID, **value)


def build_question_service(retrieval, generator, validator, settings):
    from veridossier.generation.questions import QuestionAnsweringService

    return QuestionAnsweringService(
        retrieval_service=retrieval,
        generator=generator,
        citation_validator=validator,
        settings=settings,
    )


def raw_selection_success(claims, quote_options) -> bool:
    if not claims:
        return False
    options = {option.quote_id: option for option in quote_options}
    return all(
        claim.quote_id in options and claim.chunk_id == options[claim.quote_id].chunk_id
        for claim in claims
    )


def raw_quote_success(claims, quote_options) -> bool:
    if not claims:
        return False
    options = {option.quote_id: option for option in quote_options}
    return all(
        claim.quote_id in options and claim.quote == options[claim.quote_id].quote
        for claim in claims
    )


def language_compliant(text: str, expected: str) -> bool:
    normalized = re.sub(r"[^a-zàâçéèêëîïôùûüÿœæÀ-ÿ ]", " ", text.casefold())
    tokens = set(normalized.split())
    if expected == "fr":
        return len(tokens & FRENCH_MARKERS) >= 2 and not tokens & {"yes", "no", "the", "is", "for"}
    return len(tokens & ENGLISH_MARKERS) >= 2 and not tokens & {"oui", "non", "le", "la", "les", "pour"}


def probe_external_socket_is_blocked() -> bool:
    try:
        with socket.create_connection(("1.1.1.1", 443), timeout=0.5):
            return False
    except OSError:
        return True


def build_report(*, cases, results, model_path, model_sha256, settings, network_probe_blocked) -> dict[str, Any]:
    answerable = [result for result in results if result["answerable"]]
    unanswerable = [result for result in results if not result["answerable"]]
    json_valid_count = sum(result["json_valid"] for result in results)
    selection_count = sum(result["citation_selection_valid"] for result in answerable)
    quote_count = sum(result["raw_quote_valid"] for result in answerable)
    validated_citation_count = sum(
        result["citation_validation_passed"] for result in answerable
    )
    language_count = sum(result["language_compliant"] is True for result in answerable)
    raw_language_count = sum(result["raw_language_compliant"] is True for result in answerable)
    supported_count = sum(result["supported_answer"] for result in answerable)
    abstention_count = sum(result["useful_abstention"] for result in unanswerable)
    non_loopback = sorted({host for result in results for host in result["non_loopback_connections"]})
    summary = {
        "question_count": len(results),
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "json_validity": ratio(json_valid_count, len(results)),
        "citation_selection_success": ratio(selection_count, len(answerable)),
        "raw_quote_validity": ratio(quote_count, len(answerable)),
        "validated_citation_success": ratio(validated_citation_count, len(answerable)),
        "language_compliance": ratio(language_count, len(answerable)),
        "raw_language_compliance": ratio(raw_language_count, len(answerable)),
        "supported_answer_rate": ratio(supported_count, len(answerable)),
        "useful_abstention_rate": ratio(abstention_count, len(unanswerable)),
        "fallback_frequency": ratio(sum(result["fallback_used"] for result in results), len(results)),
        "median_total_latency_ms": median([result["total_latency_ms"] for result in results]),
        "max_total_latency_ms": max((result["total_latency_ms"] for result in results), default=0),
        "peak_memory_mb": max((result["peak_memory_mb"] for result in results), default=0),
        "zero_egress": {
            "python_network_probe_blocked": network_probe_blocked,
            "non_loopback_connections_observed": non_loopback,
            "offline_flag_used": True,
            "local_model_path_used": True,
        },
    }
    summary["pilot_gate_passed"] = all(
        [
            summary["json_validity"] >= 0.95,
            summary["citation_selection_success"] >= 0.90,
            summary["validated_citation_success"] >= 0.90,
            summary["language_compliance"] >= 0.95,
            summary["useful_abstention_rate"] is not None
            and summary["useful_abstention_rate"] >= 0.80,
            network_probe_blocked,
            not non_loopback,
        ]
    )
    return {
        "pilot_version": PROMPT_VERSION,
        "model": {"reference": "ggml-org/Qwen3-1.7B-GGUF:Q4_K_M", "path": str(model_path), "sha256": model_sha256},
        "configuration": {
            "context_size": 4_096,
            "max_output_tokens": 512,
            "temperature": settings.generation_temperature,
            "seed": settings.generation_seed,
            "max_evidence_passages": 5,
            "generation_model_auto_download": False,
            "generation_grammar_path": "config/generation-answer.gbnf",
            "zero_egress": True,
        },
        "cases": [{"id": case["id"], "source_pdf": case["source_pdf"], "source_page": case["source_page"]} for case in cases],
        "summary": summary,
        "results": results,
    }


def build_freeze_config(questions_path: Path, model_path: Path, model_sha256: str, settings: Settings) -> dict[str, Any]:
    grammar_path = settings.generation_grammar_path
    if grammar_path is not None:
        try:
            grammar_path_value = str(grammar_path.relative_to(PROJECT_ROOT))
        except ValueError:
            grammar_path_value = str(grammar_path)
    else:
        grammar_path_value = None
    return {
        "status": "frozen_after_generation_pilot",
        "pilot_version": PROMPT_VERSION,
        "model_reference": settings.generation_model_ref,
        "model_path": str(model_path.relative_to(PROJECT_ROOT)),
        "model_sha256": model_sha256,
        "context_size": settings.generation_context_size,
        "max_output_tokens": settings.generation_max_tokens,
        "temperature": settings.generation_temperature,
        "seed": settings.generation_seed,
        "max_evidence_passages": settings.generation_max_evidence_passages,
        "retrieval_chunk_size_tokens": settings.retrieval_chunk_size_tokens,
        "retrieval_chunk_overlap_tokens": settings.retrieval_chunk_overlap_tokens,
        "generation_model_auto_download": settings.generation_model_auto_download,
        "generation_grammar_path": grammar_path_value,
        "zero_egress": settings.zero_egress,
        "pilot_questions_sha256": sha256_file(questions_path),
    }


def read_checksum_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def median(values: list[int]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return round((ordered[middle - 1] + ordered[middle]) / 2, 1)


def print_summary(report: dict[str, Any]) -> None:
    summary = report["summary"]
    print("Pilot summary:")
    for key in (
        "json_validity",
        "citation_selection_success",
        "raw_quote_validity",
        "validated_citation_success",
        "language_compliance",
        "supported_answer_rate",
        "useful_abstention_rate",
    ):
        print(f"  {key}: {summary[key]}")
    print(f"  median_total_latency_ms: {summary['median_total_latency_ms']}")
    print(f"  peak_memory_mb: {summary['peak_memory_mb']}")
    print(f"  pilot_gate_passed: {summary['pilot_gate_passed']}")


if __name__ == "__main__":
    main()
