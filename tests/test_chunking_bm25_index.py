import json

import numpy as np

from rag.bm25 import BM25
from rag.chunking import chunk_document
from rag.index import DenseIndex
from rag.retriever import corpus_fingerprint


def words(s: str) -> int:
    return len(s.split())


def test_chunks_respect_budget_and_carry_title():
    text = " ".join(f"Sentence number {i} has five words." for i in range(40))
    chunks = chunk_document("Title Here", text, words, max_tokens=20)
    assert len(chunks) > 1
    for c in chunks:
        assert c.startswith("Title Here. ")
        assert words(c) <= 20
    # nothing is lost: every sentence index appears in some chunk
    joined = " ".join(chunks)
    for i in range(40):
        assert f"number {i} " in joined + " "


def test_long_sentence_is_split_by_words():
    text = " ".join(["w"] * 50)
    chunks = chunk_document("", text, words, max_tokens=10)
    assert all(words(c) <= 10 for c in chunks)
    assert sum(words(c) for c in chunks) == 50


def test_unchunked_is_one_chunk_with_full_text():
    text = " ".join(["w"] * 500)
    chunks = chunk_document("T", text, words, max_tokens=None)
    assert len(chunks) == 1
    assert chunks[0].startswith("T. ") and words(chunks[0]) == 501  # "T." + 500 words


def test_empty_document_gives_no_chunks():
    assert chunk_document("", "   ", words, max_tokens=10) == []


def test_bm25_ranks_matching_document_first():
    ids = ["d1", "d2", "d3"]
    texts = ["cancer cells grow fast", "statins lower cholesterol", "cholesterol and heart disease"]
    bm = BM25(ids, texts)
    assert bm.search("cholesterol", k=3) == ["d2", "d3"]
    assert bm.search("unrelated words", k=3) == []


def test_dense_index_max_pools_chunks_into_unique_docs():
    # doc 0 has two chunks; the best chunk of doc 0 wins and doc 0 appears once.
    emb = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32)
    chunk_doc = np.array([0, 0, 1])
    idx = DenseIndex(emb, chunk_doc, ["A", "B"])
    assert idx.search(np.array([1.0, 0.0]), k=2) == ["A", "B"]
    assert idx.search(np.array([0.0, 1.0]), k=2) == ["B", "A"]
    assert len(set(idx.search(np.array([1.0, 0.0]), k=2))) == 2


def test_dense_index_cache_is_invalidated_by_fingerprint(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text('{"_id":"1"}\n', encoding="utf-8")
    fp = corpus_fingerprint(corpus, {"max_chunk_tokens": 128})
    idx = DenseIndex(np.eye(2, dtype=np.float32), np.array([0, 1]), ["1", "2"])
    idx.save(tmp_path / "cache", fp)
    assert DenseIndex.load(tmp_path / "cache", fp) is not None

    corpus.write_text('{"_id":"1","text":"changed"}\n', encoding="utf-8")
    fp2 = corpus_fingerprint(corpus, {"max_chunk_tokens": 128})
    assert DenseIndex.load(tmp_path / "cache", fp2) is None
    assert DenseIndex.load(tmp_path / "cache", corpus_fingerprint(corpus, {"max_chunk_tokens": 64})) is None
    assert DenseIndex.load(tmp_path / "missing", fp) is None
    json.dumps(fp)  # fingerprint must be JSON-serialisable
