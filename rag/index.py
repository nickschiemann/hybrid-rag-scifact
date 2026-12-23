"""Exact dense vector index over chunk embeddings, with max-pooling from chunks to documents.

Why exact numpy search: SciFact has 5,183 documents, which give 21,218 chunk vectors of 384 dims
(about 32 MB as float32). One matrix-vector product over all chunks runs in a few milliseconds on a CPU.
An ANN index (HNSW, FAISS) would add a dependency and approximation error, for no measurable gain at this size.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class DenseIndex:
    def __init__(self, embeddings: np.ndarray, chunk_doc: np.ndarray, doc_ids: list[str]):
        if embeddings.shape[0] != len(chunk_doc):
            raise ValueError("one doc index per chunk embedding")
        self.embeddings = embeddings.astype(np.float32, copy=False)
        self.chunk_doc = chunk_doc.astype(np.int64, copy=False)
        self.doc_ids = doc_ids

    def search(self, query_vec: np.ndarray, k: int = 100) -> list[str]:
        """Top-k documents. A document's score is its best chunk, so each doc appears once."""
        chunk_scores = self.embeddings @ query_vec.astype(np.float32)
        best = np.full(len(self.doc_ids), -np.inf, dtype=np.float32)
        np.maximum.at(best, self.chunk_doc, chunk_scores)
        k = min(k, len(self.doc_ids))
        top = np.argpartition(-best, k - 1)[:k]
        top = top[np.argsort(-best[top], kind="stable")]
        return [self.doc_ids[i] for i in top if np.isfinite(best[i])]

    def save(self, directory: Path, fingerprint: dict) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.embeddings)
        np.save(directory / "chunk_doc.npy", self.chunk_doc)
        (directory / "meta.json").write_text(
            json.dumps({"fingerprint": fingerprint, "doc_ids": self.doc_ids}), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path, fingerprint: dict) -> "DenseIndex | None":
        """Return the cached index, or None if it is missing or was built with different settings."""
        meta_path = directory / "meta.json"
        if not meta_path.exists():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("fingerprint") != fingerprint:
            return None
        return cls(
            np.load(directory / "embeddings.npy"),
            np.load(directory / "chunk_doc.npy"),
            meta["doc_ids"],
        )
