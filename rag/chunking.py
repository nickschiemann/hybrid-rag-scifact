"""Sentence-packed chunks. Each chunk carries the title and fits a token budget measured with the embedder's tokenizer."""
from __future__ import annotations

import re
from typing import Callable

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _units(text: str, count: Callable[[str], int], budget: int) -> list[str]:
    """Split text into sentences; any sentence over the budget is split again by words."""
    units: list[str] = []
    for sent in _SENTENCE_END.split(text.strip()):
        if not sent:
            continue
        if count(sent) <= budget:
            units.append(sent)
            continue
        piece: list[str] = []
        for word in sent.split():
            if piece and count(" ".join(piece + [word])) > budget:
                units.append(" ".join(piece))
                piece = []
            piece.append(word)
        if piece:
            units.append(" ".join(piece))
    return units


def chunk_document(title: str, text: str, count: Callable[[str], int], max_tokens: int | None) -> list[str]:
    """Return chunk texts for one document.

    max_tokens=None means no chunking: the whole title+text is one chunk (the encoder truncates it).
    Otherwise every chunk, title included, is at most max_tokens according to `count`.
    """
    title = title.strip()
    prefix = f"{title}. " if title else ""
    if max_tokens is None:
        return [(prefix + text.strip()).strip()] if (prefix + text).strip() else []

    chunks: list[str] = []
    current: list[str] = []
    for unit in _units(text, lambda s: count(prefix + s), max_tokens):
        candidate = " ".join(current + [unit])
        if current and count(prefix + candidate) > max_tokens:
            chunks.append(prefix + " ".join(current))
            current = [unit]
        else:
            current.append(unit)
    if current:
        chunks.append(prefix + " ".join(current))
    if not chunks and title:
        chunks.append(prefix.strip())
    return [c.strip() for c in chunks]
