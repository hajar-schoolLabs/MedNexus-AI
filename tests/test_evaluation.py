import pandas as pd
import pytest
from src.evaluation import add_labels, compare, evaluate, metrics_for


def make_df():
    return pd.DataFrame({
        "question_id": ["q1", "q1", "q1"],
        "passage_id": ["a", "b", "c"],
        "bm25_rank": [1, 2, None],
        "embedding_rank": [None, 2, 1],
        "best_retrieval_rank": [1, 2, 1],
        "reranker_score": [0.1, 0.9, 0.5],
        "relevant": [0, 1, 0],
    })


def test_metrics_when_the_first_relevant_passage_is_second():
    m = metrics_for([0, 1, 0], n_relevant=1)
    assert m["P@1"] == 0 and m["Hit@5"] == 1 and m["MRR"] == 0.5
    assert m["nDCG@10"] == pytest.approx(0.6309, abs=1e-3)


def test_no_relevant_passage_gives_zero():
    m = metrics_for([0, 0], n_relevant=0)
    assert m["P@1"] == 0 and m["MRR"] == 0 and m["nDCG@10"] == 0


def test_the_reranker_moves_the_relevant_passage_to_the_top():
    table, per_q = evaluate(make_df(), ["BM25", "BM25 + reranker"])
    assert table.loc["BM25", "P@1"] == 0
    assert table.loc["BM25 + reranker", "P@1"] == 1
    assert compare(per_q, "BM25", "BM25 + reranker") == {"better": 1, "worse": 0, "same": 0}


def test_union_respects_the_pool_size():
    table, _ = evaluate(make_df(), ["Union + reranker"], k=1)   # only a and c are in a top-1
    assert table.loc["Union + reranker", "P@1"] == 0


def test_add_labels_refuses_missing_annotations():
    pool = make_df().drop(columns="relevant")
    ann = pd.DataFrame({"question_id": ["q1"], "passage_id": ["a"], "relevant": [1]})
    with pytest.raises(ValueError):
        add_labels(pool, ann)
