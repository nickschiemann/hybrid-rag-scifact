"""Evaluate BM25, dense, hybrid and hybrid+re-rank on the 300 SciFact test queries.

    .venv/bin/python -m rag.evaluate

Writes results/retrieval.json and results/run_<system>.json (top 100 doc ids per query).
Latency is per query, batch size 1, end to end (query encoding included), after one warm-up call.
"""
from __future__ import annotations

import json
import time
from statistics import median, quantiles

from rag.data import load_corpus, load_qrels, load_queries
from rag.metrics import evaluate_run
from rag.paths import DATA_DIR, RESULTS_DIR
from rag.retriever import build_retriever

SYSTEMS = ["bm25", "dense", "hybrid", "hybrid_rerank"]


def run_system(retriever, name: str, queries: dict[str, str]) -> tuple[dict[str, list[str]], list[float]]:
    fn = {
        "bm25": retriever.bm25_search,
        "dense": retriever.dense_search,
        "hybrid": retriever.hybrid,
        "hybrid_rerank": retriever.hybrid_rerank,
    }[name]
    first_qid = next(iter(queries))
    fn(queries[first_qid])  # warm-up, not timed
    run: dict[str, list[str]] = {}
    latencies: list[float] = []
    for qid, text in queries.items():
        t0 = time.perf_counter()
        ranked = fn(text)
        latencies.append((time.perf_counter() - t0) * 1000)
        run[qid] = ranked[:100]
    return run, latencies


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    docs = load_corpus()
    qrels = load_qrels("test")
    queries = load_queries(qrels)
    assert len(queries) == 300 and len(docs) == 5183, (len(queries), len(docs))
    retriever = build_retriever(use_chunks=True)

    report = {
        "dataset": "BEIR SciFact, test split (queries with at least one positive judgement)",
        "n_queries": len(queries),
        "n_docs": len(docs),
        "device": "cpu",
        "chunk_tokens": 128,
        "rerank_depth": 50,
        "latency_note": "per query, batch size 1, CPU, shared machine: expect noise of tens of percent",
        "systems": {},
    }
    for name in SYSTEMS:
        run, lat = run_system(retriever, name, queries)
        metrics = evaluate_run(run, qrels)
        q = quantiles(lat, n=20)
        report["systems"][name] = {
            "ndcg@10": metrics["ndcg@10"],
            "recall@10": metrics["recall@10"],
            "mrr@10": metrics["mrr@10"],
            "recall@100": metrics["recall@100"],
            "latency_ms_p50": median(lat),
            "latency_ms_p95": q[18],
        }
        (RESULTS_DIR / f"run_{name}.json").write_text(json.dumps(run), encoding="utf-8")
        print(name, {k: round(v, 4) for k, v in report["systems"][name].items()}, flush=True)

    (RESULTS_DIR / "retrieval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("wrote", RESULTS_DIR / "retrieval.json")


if __name__ == "__main__":
    main()
