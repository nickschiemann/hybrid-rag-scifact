"""Load BEIR SciFact: corpus, queries and qrels. Only positive judgements count as relevant."""
from __future__ import annotations

import csv
import json

from rag.paths import DATA_DIR


def load_corpus(path=DATA_DIR / "corpus.jsonl") -> dict[str, dict[str, str]]:
    """doc_id -> {"title", "text"}, in file order."""
    docs: dict[str, dict[str, str]] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            docs[str(d["_id"])] = {"title": d.get("title") or "", "text": d.get("text") or ""}
    return docs


def load_qrels(split: str = "test", path=None) -> dict[str, dict[str, int]]:
    """query_id -> {doc_id: relevance}, positive judgements only."""
    qrels: dict[str, dict[str, int]] = {}
    with open(path or DATA_DIR / "qrels" / f"{split}.tsv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            score = int(row["score"])
            if score > 0:
                qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = score
    return qrels


def load_queries(qrels: dict[str, dict[str, int]]) -> dict[str, str]:
    """query_id -> text, restricted to the queries that appear in qrels."""
    queries: dict[str, str] = {}
    with open(DATA_DIR / "queries.jsonl", encoding="utf-8") as fh:
        for line in fh:
            q = json.loads(line)
            qid = str(q["_id"])
            if qid in qrels:
                queries[qid] = q["text"]
    return queries
