"""Grounded answers with citations and abstention.

    .venv/bin/python -m rag.ask "question or claim" [--json]

The top passages are numbered 1..K. The model cites passage numbers; this code maps them to
doc ids, so a citation can only name a document that was shown to the model.
Stdout with --json is exactly one JSON object. Errors go to stderr with exit code 2.
"""
from __future__ import annotations

import argparse
import json
import sys

from rag.llm import LLMError, get_llm

K = 5
ABSTAIN_TEXT = "The retrieved passages do not contain enough evidence to answer this."

SYSTEM = (
    "You answer questions or check claims using ONLY the numbered passages from research abstracts. "
    "If the question is a claim, say whether the passages support it, contradict it, or do neither. "
    "Cite the passage numbers you rely on in `citations`. "
    "If the passages do neither support nor contradict the question or claim, set `abstain` to true "
    "and leave `citations` empty. Never use outside knowledge. "
    "Reply with a JSON object only."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "abstain": {"type": "boolean"},
        "citations": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["answer", "abstain", "citations"],
    "additionalProperties": False,
}


def build_user_prompt(question: str, passages: list[str]) -> str:
    shown = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, start=1))
    return f"Passages:\n{shown}\n\nQuestion or claim: {question}"


def parse_reply(raw: str) -> dict:
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end < start:
        raise LLMError("model reply contained no JSON object")
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LLMError(f"model reply was not valid JSON: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("answer"), str):
        raise LLMError("model reply did not match the answer schema")
    return data


def answer(question: str, retriever, llm, k: int = K) -> dict:
    retrieved = retriever.hybrid_rerank(question)[:k]
    passages = [retriever.text(d) for d in retrieved]
    raw = llm.complete(SYSTEM, build_user_prompt(question, passages), schema=SCHEMA)
    data = parse_reply(raw)

    cited: list[str] = []
    for label in data.get("citations") or []:
        # bool is a subclass of int, so exclude it explicitly
        if isinstance(label, int) and not isinstance(label, bool) and 1 <= label <= len(retrieved):
            doc = retrieved[label - 1]
            if doc not in cited:
                cited.append(doc)

    abstained = bool(data.get("abstain")) or not cited
    if abstained:
        return {"answer": ABSTAIN_TEXT, "citations": [], "abstained": True, "retrieved": retrieved}
    return {"answer": data["answer"].strip(), "citations": cited, "abstained": False, "retrieved": retrieved}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask the SciFact index a question or check a claim.")
    parser.add_argument("question")
    parser.add_argument("--json", action="store_true", help="print one JSON object on stdout")
    args = parser.parse_args(argv)

    from rag.retriever import build_retriever

    try:
        result = answer(args.question, build_retriever(), get_llm())
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result))
    else:
        print(result["answer"])
        for doc in result["citations"]:
            print(f"  cited: {doc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
