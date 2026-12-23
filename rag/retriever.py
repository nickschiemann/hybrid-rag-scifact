"""Retrieval pipeline: BM25, dense, RRF hybrid, and cross-encoder re-ranking.

Defaults were chosen before any run and were not tuned on test queries.
"""
from __future__ import annotations

import hashlib
from typing import Callable

import numpy as np

from rag.bm25 import BM25
from rag.chunking import chunk_document
from rag.data import load_corpus
from rag.fusion import rrf
from rag.index import DenseIndex
from rag.paths import CACHE_DIR, DATA_DIR, EMBED_DIR, EMBED_MODEL, RERANK_DIR

CHUNK_TOKENS = 128       # body budget per chunk, title included, measured by the embedder tokenizer
RERANK_DEPTH = 50        # hybrid candidates passed to the cross-encoder
RRF_K = 60               # standard RRF constant
CANDIDATES = 100         # per-system candidate list depth


class Retriever:
    def __init__(
        self,
        doc_ids: list[str],
        doc_texts: dict[str, str],
        bm25: BM25,
        dense: DenseIndex,
        embed_query: Callable[[str], np.ndarray],
        rerank_scores: Callable[[str, list[str]], np.ndarray] | None = None,
    ):
        self.doc_ids = doc_ids
        self.doc_texts = doc_texts
        self.bm25 = bm25
        self.dense = dense
        self.embed_query = embed_query
        self.rerank_scores = rerank_scores

    def text(self, doc_id: str) -> str:
        return self.doc_texts[doc_id]

    def bm25_search(self, query: str, k: int = CANDIDATES) -> list[str]:
        return self.bm25.search(query, k)

    def dense_search(self, query: str, k: int = CANDIDATES) -> list[str]:
        return self.dense.search(self.embed_query(query), k)

    def hybrid(self, query: str, k: int = CANDIDATES) -> list[str]:
        return rrf([self.bm25_search(query, CANDIDATES), self.dense_search(query, CANDIDATES)], k=RRF_K, top=k)

    def hybrid_rerank(self, query: str, k: int = CANDIDATES, depth: int = RERANK_DEPTH) -> list[str]:
        """Re-rank the top `depth` hybrid docs; docs below that keep their hybrid order."""
        if self.rerank_scores is None:
            raise RuntimeError("this retriever has no re-ranker")
        cands = self.hybrid(query, k)
        head, tail = cands[:depth], cands[depth:]
        if not head:
            return tail
        scores = self.rerank_scores(query, [self.doc_texts[d] for d in head])
        order = np.argsort(-np.asarray(scores), kind="stable")
        return [head[i] for i in order] + tail


def corpus_fingerprint(path, extra: dict) -> dict:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"corpus_sha256": digest, **extra}


def _doc_text(doc: dict[str, str]) -> str:
    return f"{doc['title']}. {doc['text']}".strip() if doc["title"] else doc["text"]


def build_dense(
    docs: dict[str, dict[str, str]],
    encoder,
    count_tokens: Callable[[str], int],
    max_chunk_tokens: int | None,
    cache_dir,
    fingerprint: dict,
) -> DenseIndex:
    """Load the cached dense index if its fingerprint matches; otherwise embed and cache it."""
    cached = DenseIndex.load(cache_dir, fingerprint)
    if cached is not None:
        return cached
    doc_ids = list(docs)
    chunk_texts: list[str] = []
    chunk_doc: list[int] = []
    for i, doc_id in enumerate(doc_ids):
        for chunk in chunk_document(docs[doc_id]["title"], docs[doc_id]["text"], count_tokens, max_chunk_tokens):
            chunk_texts.append(chunk)
            chunk_doc.append(i)
    emb = encoder.encode(chunk_texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
    index = DenseIndex(np.asarray(emb, dtype=np.float32), np.asarray(chunk_doc), doc_ids)
    index.save(cache_dir, fingerprint)
    return index


def load_models(embed_dir=EMBED_DIR, rerank_dir=RERANK_DIR, device: str = "cpu"):
    """Load the local SentenceTransformer (and lazily the CrossEncoder). Never touches the network."""
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(str(embed_dir), device=device, local_files_only=True)
    state: dict = {}

    def rerank_scores(query: str, texts: list[str]) -> np.ndarray:
        if "ce" not in state:
            from sentence_transformers import CrossEncoder

            state["ce"] = CrossEncoder(str(rerank_dir), device=device, local_files_only=True)
        return np.asarray(state["ce"].predict([(query, t) for t in texts], batch_size=16))

    return encoder, rerank_scores


def build_retriever(use_chunks: bool = True, data_dir=DATA_DIR, cache_root=CACHE_DIR, device: str = "cpu") -> Retriever:
    """Build a retriever over the full SciFact corpus, using the on-disk index cache when valid."""
    corpus_path = data_dir / "corpus.jsonl"
    docs = load_corpus(corpus_path)
    doc_ids = list(docs)
    texts = [_doc_text(docs[d]) for d in doc_ids]
    encoder, rerank_scores = load_models(device=device)
    max_len = int(encoder.max_seq_length)
    max_chunk = CHUNK_TOKENS if use_chunks else None
    tag = f"chunk{max_chunk}" if use_chunks else "unchunked"
    fingerprint = corpus_fingerprint(
        corpus_path,
        {"embedder": EMBED_MODEL, "max_chunk_tokens": max_chunk, "max_seq_length": max_len, "title_prefix": True},
    )

    def count_tokens(s: str) -> int:
        return len(encoder.tokenizer.encode(s, add_special_tokens=False))

    dense = build_dense(docs, encoder, count_tokens, max_chunk, cache_root / f"dense-{tag}", fingerprint)
    bm25 = BM25(doc_ids, texts)

    def embed_query(q: str) -> np.ndarray:
        return np.asarray(encoder.encode([q], normalize_embeddings=True, convert_to_numpy=True)[0], dtype=np.float32)

    doc_texts = dict(zip(doc_ids, texts))
    return Retriever(doc_ids, doc_texts, bm25, dense, embed_query, rerank_scores)
