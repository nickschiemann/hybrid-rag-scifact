"""Okapi BM25 over a small in-memory inverted index. Lowercased word tokens, no stemming, no stopwords."""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25:
    def __init__(self, doc_ids: list[str], texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.doc_ids = doc_ids
        self.k1, self.b = k1, b
        n = len(texts)
        lengths = np.zeros(n, dtype=np.float32)
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for i, text in enumerate(texts):
            toks = tokenize(text)
            lengths[i] = len(toks)
            for term, tf in Counter(toks).items():
                idx, tfs = postings.setdefault(term, ([], []))
                idx.append(i)
                tfs.append(tf)
        self.avgdl = float(lengths.mean()) if n else 0.0
        self.lengths = lengths
        self.postings = {
            term: (np.asarray(idx, dtype=np.int64), np.asarray(tfs, dtype=np.float32))
            for term, (idx, tfs) in postings.items()
        }
        self.idf = {
            term: math.log(1 + (n - len(idx) + 0.5) / (len(idx) + 0.5))
            for term, (idx, _) in self.postings.items()
        }

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.doc_ids), dtype=np.float32)
        for term in set(tokenize(query)):
            if term not in self.postings:
                continue
            idx, tf = self.postings[term]
            norm = tf + self.k1 * (1 - self.b + self.b * self.lengths[idx] / max(self.avgdl, 1e-9))
            out[idx] += self.idf[term] * tf * (self.k1 + 1) / norm
        return out

    def search(self, query: str, k: int = 100) -> list[str]:
        s = self.scores(query)
        top = np.argsort(-s, kind="stable")[:k]
        return [self.doc_ids[i] for i in top if s[i] > 0]
