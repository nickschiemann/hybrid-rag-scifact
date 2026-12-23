import math

import pytest

from rag.fusion import rrf
from rag.metrics import evaluate_run, mrr_at_k, ndcg_at_k, recall_at_k


def test_ndcg_perfect_and_hand_computed():
    rel = {"a": 1, "b": 1}
    assert ndcg_at_k(["a", "b", "x"], rel, 10) == pytest.approx(1.0)
    # relevant doc at rank 2 only: dcg = 1/log2(3); ideal = 1/log2(2) = 1
    assert ndcg_at_k(["x", "a"], {"a": 1}, 10) == pytest.approx(1 / math.log2(3))


def test_recall_and_mrr():
    rel = {"a": 1, "b": 1, "c": 1, "d": 1}
    ranked = ["x", "a", "y", "b"]
    assert recall_at_k(ranked, rel, 2) == pytest.approx(0.25)
    assert recall_at_k(ranked, rel, 4) == pytest.approx(0.5)
    assert mrr_at_k(ranked, rel, 10) == pytest.approx(0.5)
    assert mrr_at_k(["x"], rel, 10) == 0.0


def test_evaluate_run_averages_and_treats_missing_as_empty():
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    run = {"q1": ["a"]}  # q2 missing
    m = evaluate_run(run, qrels)
    assert m["ndcg@10"] == pytest.approx(0.5)
    assert m["mrr@10"] == pytest.approx(0.5)
    assert m["recall@10"] == pytest.approx(0.5)


def test_rrf_hand_computed_scores():
    # d1: rank1 in A (1/61) + rank2 in B (1/62); d2: rank2 in A (1/62) + rank1 in B (1/61)
    fused = rrf([["d1", "d2", "d3"], ["d2", "d1"]], k=60, top=3)
    assert fused[:2] == ["d1", "d2"] or fused[:2] == ["d2", "d1"]
    assert set(fused[:2]) == {"d1", "d2"}
    assert fused[2] == "d3"


def test_rrf_rewards_agreement_and_respects_top():
    # b: 1/62+1/62 = 0.032258 ; c: 1/63+1/61 = 0.032266 ; a and d appear in one list only.
    fused = rrf([["a", "b", "c"], ["c", "b", "d"]], k=60, top=2)
    assert fused == ["c", "b"]
    assert len(set(fused)) == len(fused)
