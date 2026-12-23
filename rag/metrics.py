"""IR metrics with binary or graded relevance (BEIR-style nDCG)."""
from __future__ import annotations

import math
from statistics import mean


def ndcg_at_k(ranked: list[str], rel: dict[str, int], k: int = 10) -> float:
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(rel.values(), reverse=True)[:k]))
    return dcg / ideal if ideal > 0 else 0.0


def recall_at_k(ranked: list[str], rel: dict[str, int], k: int) -> float:
    return len(set(ranked[:k]) & set(rel)) / len(rel)


def mrr_at_k(ranked: list[str], rel: dict[str, int], k: int = 10) -> float:
    for i, d in enumerate(ranked[:k]):
        if d in rel:
            return 1.0 / (i + 1)
    return 0.0


def evaluate_run(run: dict[str, list[str]], qrels: dict[str, dict[str, int]]) -> dict[str, float]:
    """Average metrics over every query in qrels. Missing runs count as empty rankings."""
    per_query = {
        "ndcg@10": [], "recall@10": [], "mrr@10": [], "recall@100": [],
    }
    for qid, rel in qrels.items():
        ranked = run.get(qid, [])
        per_query["ndcg@10"].append(ndcg_at_k(ranked, rel, 10))
        per_query["recall@10"].append(recall_at_k(ranked, rel, 10))
        per_query["mrr@10"].append(mrr_at_k(ranked, rel, 10))
        per_query["recall@100"].append(recall_at_k(ranked, rel, 100))
    return {name: mean(vals) for name, vals in per_query.items()}
