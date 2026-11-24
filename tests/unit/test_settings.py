"""Tests for the proposal-defined retrieval settings."""

import pytest
from pydantic import ValidationError

from veridossier.settings import Settings


def test_retrieval_protocol_defaults_are_pinned() -> None:
    settings = Settings()

    assert settings.retrieval_chunk_size_tokens == 300
    assert settings.retrieval_chunk_overlap_tokens == 60
    assert settings.generation_max_evidence_passages == 5


def test_retrieval_overlap_must_leave_forward_progress() -> None:
    with pytest.raises(ValidationError, match="must be smaller"):
        Settings(retrieval_chunk_size_tokens=60, retrieval_chunk_overlap_tokens=60)
