"""Ablation: dense retrieval with 128-token chunks vs one vector per document (truncated at 256 tokens).

    .venv/bin/python -m rag.ablation

Writes results/ablation.json. Chunk size was fixed before this run; this is a report, not a tuning step.
"""
from __future__ import annotations

import json
import time
from statistics import median

from rag.data import load_corpus, load_qrels, load_queries
from rag.metrics import evaluate_run
from rag.paths import RESULTS_DIR
from rag.retriever import build_retriever, load_models


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    docs = load_corpus()
    qrels = load_qrels("test")
    queries = load_queries(qrels)
    out: dict = {"dataset": "BEIR SciFact test, 300 queries", "systems": {}}
    for name, use_chunks in [("dense_chunked_128", True), ("dense_unchunked", False)]:
        r = build_retriever(use_chunks=use_chunks)
        run = {}
        times = []
        r.dense_search(next(iter(queries.values())))
        for qid, text in queries.items():
            t0 = time.perf_counter()
            run[qid] = r.dense_search(text)
            times.append((time.perf_counter() - t0) * 1000)
        m = evaluate_run(run, qrels)
        out["systems"][name] = {**m, "latency_ms_p50": median(times), "n_vectors": int(r.dense.embeddings.shape[0])}
        print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in out["systems"][name].items()}, flush=True)
    # Share of documents longer than the encoder's window (these are truncated when unchunked).
    encoder, _ = load_models()
    limit = int(encoder.max_seq_length)
    lengths = [len(encoder.tokenizer.encode(f"{d['title']}. {d['text']}", add_special_tokens=False)) for d in docs.values()]
    out["max_seq_length"] = limit
    out["docs_over_window_share"] = sum(n + 2 > limit for n in lengths) / len(lengths)
    (RESULTS_DIR / "ablation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", RESULTS_DIR / "ablation.json")


if __name__ == "__main__":
    main()
