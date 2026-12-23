"""Paired bootstrap over the saved run files: how sure is each nDCG@10 difference?

    .venv/bin/python -m rag.significance

Reads results/run_*.json and SciFact test qrels, resamples the 300 test queries with replacement
(seeded, 10,000 times), and reports the mean difference and a 95% interval. Writes results/significance.json.
"""
from __future__ import annotations

import json

import numpy as np

from rag.data import load_qrels
from rag.metrics import ndcg_at_k
from rag.paths import RESULTS_DIR

PAIRS = [("hybrid", "dense"), ("hybrid", "bm25"), ("dense", "bm25"), ("hybrid_rerank", "hybrid")]


def per_query_ndcg(name: str, qrels: dict) -> np.ndarray:
    run = json.loads((RESULTS_DIR / f"run_{name}.json").read_text(encoding="utf-8"))
    return np.array([ndcg_at_k(run.get(qid, []), rel, 10) for qid, rel in qrels.items()])


def main() -> None:
    qrels = load_qrels("test")
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(qrels), size=(10_000, len(qrels)))
    out = {"metric": "ndcg@10", "queries": len(qrels), "resamples": 10_000, "pairs": {}}
    cache: dict[str, np.ndarray] = {}
    for a, b in PAIRS:
        for name in (a, b):
            cache.setdefault(name, per_query_ndcg(name, qrels))
        diff = cache[a] - cache[b]
        boots = diff[idx].mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out["pairs"][f"{a} - {b}"] = {
            "mean_diff": float(diff.mean()),
            "ci95": [float(lo), float(hi)],
            "share_of_resamples_a_better": float((boots > 0).mean()),
        }
        print(f"{a} - {b}: {diff.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]", flush=True)
    (RESULTS_DIR / "significance.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", RESULTS_DIR / "significance.json")


if __name__ == "__main__":
    main()
