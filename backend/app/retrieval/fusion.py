"""Reciprocal Rank Fusion."""
from collections.abc import Hashable, Sequence


def rrf(rankings: Sequence[Sequence[Hashable]], k: int = 60) -> list[tuple[Hashable, float]]:
    """Each ranking is a list of ids, best first. score(id) = sum over rankings of 1 / (k + rank), rank 1-based.
    Returns (id, score) sorted by score desc; ties keep first-seen order (stable)."""
    scores: dict[Hashable, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])
