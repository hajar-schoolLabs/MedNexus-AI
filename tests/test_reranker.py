import pytest
from src.reranker import rerank


def test_rerank_sorts_by_score_and_keeps_ties_in_retrieval_order():
    assert rerank(["a", "b", "c"], [0.2, 0.9, 0.2]) == ["b", "a", "c"]


def test_rerank_needs_one_score_per_candidate():
    with pytest.raises(ValueError):
        rerank(["a", "b"], [0.5])
