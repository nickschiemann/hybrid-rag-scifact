"""Reciprocal rank fusion: score(d) = sum over rankings of 1 / (k + rank_d). Rank-based, so no score scaling."""
from __future__ import annotations

from collections import defaultdict


def rrf(rankings: list[list[str]], k: int = 60, top: int = 100) -> list[str]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] += 1.0 / (k + rank)
    # sorted() is stable, so ties keep first-seen order (BM25 results come first).
    return [d for d, _ in sorted(scores.items(), key=lambda kv: -kv[1])][:top]
