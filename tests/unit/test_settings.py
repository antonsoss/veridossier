"""Tests for the notebook's frozen application defaults."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from veridossier.settings import Settings


def test_retrieval_protocol_defaults_are_pinned() -> None:
    from veridossier import champion
    from veridossier.domain.questions import QuestionRequest

    root = Path(__file__).resolve().parents[2]
    frozen = json.loads((root / "evals/held-out/frozen.json").read_text())
    pilot = json.loads((root / "config/generation-pilot.freeze.json").read_text())
    settings = Settings(_env_file=None)
    cfg = frozen["config"]
    assert champion.FROZEN == frozen
    assert settings.generation_model_ref == pilot["model_reference"]
    assert frozen["model"] == pilot["model_sha256"]
    assert champion.QWEN_PATH == Path(pilot["model_path"])
    assert settings.retrieval_chunk_size_tokens == cfg["chunk"]
    assert settings.retrieval_chunk_overlap_tokens == cfg["overlap"]
    ask = QuestionRequest(workspace_id="demo", question="Question?")
    assert settings.generation_max_evidence_passages == ask.limit == cfg["k"]
    assert cfg["scope"] == "all" and not ask.document_ids and not ask.agency_filters
    assert cfg["retriever"] == "hybrid" and not settings.reranker_enabled


def test_retrieval_overlap_must_leave_forward_progress() -> None:
    with pytest.raises(ValidationError, match="must be smaller"):
        Settings(retrieval_chunk_size_tokens=60, retrieval_chunk_overlap_tokens=60)
