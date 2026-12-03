"""Regression checks for bilingual sentence boundaries and evidence replay."""

import re
from types import SimpleNamespace

import pytest

from tools import model_chunking as experiment
from tools.sentence_chunks import sentence_chunks
from veridossier.domain.evidence import EvidenceChunk
from veridossier.domain.search import SearchRequest


class WordTokenizer:
    def offset_mapping(self, text):
        return [m.span() for m in re.finditer(r"\S+", text)]


@pytest.mark.parametrize(
    ("lang", "text", "expected"),
    [
        (
            "en",
            "Dr. Roy agreed. It worked. Results followed.",
            ["Dr. Roy agreed. It worked.", "It worked. Results followed."],
        ),
        (
            "fr",
            "Mme Roy répond. Tout va bien. Puis vient Paul.",
            ["Mme Roy répond. Tout va bien.", "Tout va bien. Puis vient Paul."],
        ),
    ],
)
def test_whole_sentences_and_bounded_overlap(lang, text, expected):
    limit, overlap = (5, 2) if lang == "en" else (6, 3)
    assert (
        list(sentence_chunks(text, lang, WordTokenizer(), limit, overlap)) == expected
    )


def test_oversized_sentence_and_empty_page():
    tokenizer = WordTokenizer()
    assert list(
        sentence_chunks("Un deux trois quatre cinq six.", "fr", tokenizer, 4, 1)
    ) == ["Un deux trois quatre", "quatre cinq six."]
    assert list(sentence_chunks("   ", "en", tokenizer, 3, 1)) == []


def test_replay_preserves_rank_and_rejects_changed_text():
    def read_chunk(*, chunk_id, workspace_id):
        return EvidenceChunk(
            chunk_id=chunk_id,
            document_id="doc",
            workspace_id=workspace_id,
            document_title="Book",
            agency="Health Canada",
            language="fr",
            page_number=2,
            passage_position=1,
            passage_text=chunk_id,
        )

    hits = [
        dict(chunk=id_, text=id_, product="01", lang="fr", page=2)
        for id_ in ("second", "first")
    ]
    rows = [dict(question="Question?", evidence=hits)]
    store = SimpleNamespace(get_chunk=read_chunk)
    replay = experiment.SavedPassages(store, "demo", rows, {"doc": ("01", "fr")})
    request = SearchRequest(workspace_id="demo", query="Question?")
    assert [r.chunk_id for r in replay.search(request).results] == ["second", "first"]
    hits[1]["text"] = "Changed text"
    with pytest.raises(ValueError, match="differs"):
        experiment.SavedPassages(store, "demo", rows, {"doc": ("01", "fr")})
