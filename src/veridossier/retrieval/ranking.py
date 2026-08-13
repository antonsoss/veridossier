"""Ranking helpers for hybrid retrieval."""

from collections import defaultdict
from collections.abc import Sequence


def first_ranks(chunk_ids: Sequence[str]) -> dict[str, int]:
    """Return the first 1-based rank observed for each chunk identifier."""
    ranks: dict[str, int] = {}
    for rank, chunk_id in enumerate(chunk_ids, start=1):
        ranks.setdefault(chunk_id, rank)
    return ranks


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    *,
    k: int = 60,
) -> dict[str, float]:
    """Fuse multiple ranked result lists with reciprocal-rank fusion."""
    scores: dict[str, float] = defaultdict(float)
    for ranked_list in ranked_lists:
        for rank, chunk_id in enumerate(ranked_list, start=1):
            scores[chunk_id] += 1 / (k + rank)
    return dict(scores)
