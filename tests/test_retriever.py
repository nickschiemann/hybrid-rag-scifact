import numpy as np

from rag.retriever import Retriever


class FakeBM25:
    def __init__(self, ranking):
        self.ranking = ranking

    def search(self, query, k=100):
        return self.ranking[:k]


class FakeDense:
    def __init__(self, ranking):
        self.ranking = ranking

    def search(self, vec, k=100):
        return self.ranking[:k]


def make_retriever(bm25_rank, dense_rank, scores_fn):
    ids = ["a", "b", "c", "d", "e", "f"]
    return Retriever(
        doc_ids=ids,
        doc_texts={d: f"text {d}" for d in ids},
        bm25=FakeBM25(bm25_rank),
        dense=FakeDense(dense_rank),
        embed_query=lambda q: np.zeros(3, dtype=np.float32),
        rerank_scores=scores_fn,
    )


def test_hybrid_rerank_reorders_head_and_keeps_tail_in_hybrid_order():
    seen = {}

    def scores(query, texts):
        seen["texts"] = list(texts)
        # the last passage in the head gets the highest score, so the head order reverses
        return np.arange(len(texts), dtype=np.float32)

    r = make_retriever(list("abcdef"), list("fedcba"), scores)
    hybrid = r.hybrid("q")
    out = r.hybrid_rerank("q", k=6, depth=3)

    head, tail = hybrid[:3], hybrid[3:]
    assert seen["texts"] == [f"text {d}" for d in head]  # only the head is re-scored
    assert out[:3] == head[::-1]                          # head reordered by the scores
    assert out[3:] == tail                                # tail keeps hybrid order
    assert len(out) == len(set(out)) == 6                 # no duplicates


def test_hybrid_rerank_with_depth_larger_than_list_reranks_everything():
    r = make_retriever(list("abcdef"), list("fedcba"), lambda q, t: np.arange(len(t), dtype=np.float32))
    out = r.hybrid_rerank("q", k=6, depth=50)
    assert sorted(out) == list("abcdef") and len(set(out)) == 6


def test_hybrid_rerank_requires_a_reranker():
    import pytest

    r = make_retriever(list("abcdef"), list("fedcba"), None)
    with pytest.raises(RuntimeError):
        r.hybrid_rerank("q")
