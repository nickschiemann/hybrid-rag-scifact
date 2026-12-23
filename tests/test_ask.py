import json

import pytest

from rag.ask import answer, build_user_prompt, parse_reply
from rag.llm import LLMError


class FakeRetriever:
    """Returns a fixed ranking; `text` maps doc id to passage text."""

    def __init__(self, ranking):
        self.ranking = ranking

    def hybrid_rerank(self, query, k=100, depth=50):
        return list(self.ranking)

    def text(self, doc_id):
        return f"passage for {doc_id}"


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def complete(self, system, user, schema=None):
        self.calls.append((system, user, schema))
        return self.reply


DOCS = ["101", "102", "103", "104", "105", "106"]


def ask(reply):
    llm = FakeLLM(reply if isinstance(reply, str) else json.dumps(reply))
    return answer("a claim", FakeRetriever(DOCS), llm), llm


def test_valid_citation_maps_label_to_doc_id_and_shows_top5_only():
    res, llm = ask({"answer": "Yes, supported.", "abstain": False, "citations": [2, 4]})
    assert res["citations"] == ["102", "104"]
    assert res["abstained"] is False
    assert res["retrieved"] == DOCS[:5]  # exactly the docs shown to the model
    assert "[5] passage for 105" in llm.calls[0][1]
    assert "passage for 106" not in llm.calls[0][1]
    assert llm.calls[0][2] is not None  # schema is passed through


def test_invented_citations_are_dropped():
    res, _ = ask({"answer": "x", "abstain": False, "citations": [9, 0, -1, "3", True, 3]})
    assert res["citations"] == ["103"]
    assert res["abstained"] is False


def test_no_valid_citation_means_abstention():
    res, _ = ask({"answer": "Some text", "abstain": False, "citations": [42]})
    assert res["abstained"] is True
    assert res["citations"] == []
    assert res["answer"].startswith("The retrieved passages do not contain")


def test_explicit_abstention_clears_citations():
    res, _ = ask({"answer": "no", "abstain": True, "citations": [1]})
    assert res["abstained"] is True and res["citations"] == []


def test_malformed_json_raises_not_abstains():
    with pytest.raises(LLMError):
        ask("this is not json at all")
    with pytest.raises(LLMError):
        ask('{"answer": "x", "abstain": false, "citations": [1]')


def test_wrong_shape_raises():
    with pytest.raises(LLMError):
        ask({"abstain": False, "citations": [1]})


def test_parse_reply_tolerates_text_around_json():
    data = parse_reply('Sure:\n{"answer":"a","abstain":false,"citations":[]}\nthanks')
    assert data["answer"] == "a"


def test_prompt_numbers_passages_from_one():
    prompt = build_user_prompt("q?", ["first", "second"])
    assert "[1] first" in prompt and "[2] second" in prompt and "Question or claim: q?" in prompt
