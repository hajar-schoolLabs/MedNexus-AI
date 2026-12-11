"""Tests for the retrieval evaluation (task S-M4)."""

import pytest

from src.retrieval_evaluation import evaluate, load_candidates, save_table, to_markdown


def pool(method, query_id, relevant_ranks, depth=5, n_relevant=1):
    return [
        {"question_id": query_id, "retrieval_method": method, "retrieval_rank": str(rank),
         "is_gold": "1" if rank in relevant_ranks else "0", "n_gold": str(n_relevant)}
        for rank in range(1, depth + 1)
    ]


def by_method(table):
    return {row["method"]: row for row in table}


def test_recall_and_mrr_per_method():
    rows = (pool("bm25", "q1", [1]) + pool("bm25", "q2", [3]) + pool("bm25", "q3", [])
            + pool("embeddings", "q1", [2]) + pool("embeddings", "q2", [1]) + pool("embeddings", "q3", [5]))
    table = by_method(evaluate(rows, ks=(1, 3, 5)))
    bm25, emb = table["bm25"], table["embeddings"]
    assert bm25["questions"] == 3
    assert bm25["recall@1"] == pytest.approx(1 / 3)   # = Precision@1 with one relevant passage
    assert bm25["recall@3"] == pytest.approx(2 / 3)
    assert bm25["recall@5"] == pytest.approx(2 / 3)
    assert bm25["mrr"] == pytest.approx((1 + 1 / 3 + 0) / 3)
    assert emb["recall@1"] == pytest.approx(1 / 3)
    assert emb["recall@5"] == pytest.approx(1.0)
    assert emb["mrr"] == pytest.approx((1 / 2 + 1 + 1 / 5) / 3)


def test_recall_with_several_relevant_passages():
    table = evaluate(pool("bm25", "q1", [1, 4], n_relevant=2), ks=(1, 5))
    assert table[0]["recall@1"] == pytest.approx(0.5)
    assert table[0]["recall@5"] == pytest.approx(1.0)
    assert table[0]["mrr"] == pytest.approx(1.0)


def test_k_deeper_than_the_pool_is_refused():
    with pytest.raises(ValueError, match="larger than the candidate pool"):
        evaluate(pool("bm25", "q1", [1], depth=5), ks=(1, 10))


def test_unlabelled_pool_is_refused():
    rows = pool("bm25", "q1", [1])
    rows[0]["is_gold"] = ""
    with pytest.raises(ValueError, match="gold labels"):
        evaluate(rows, ks=(1,))


def test_empty_pool_is_refused():
    with pytest.raises(ValueError):
        evaluate([], ks=(1,))


def test_table_round_trip_and_markdown(tmp_path):
    table = evaluate(pool("bm25", "q1", [2]), ks=(1, 5))
    path = tmp_path / "results" / "metrics.csv"
    save_table(table, path)
    read = load_candidates(path)  # any CSV
    assert read[0]["method"] == "bm25" and read[0]["recall@5"] == "1.0" and read[0]["mrr"] == "0.5"
    markdown = to_markdown(table)
    assert "| method | questions | recall@1 | recall@5 | mrr |" in markdown
    assert "| bm25 | 1 | 0.000 | 1.000 | 0.500 |" in markdown
