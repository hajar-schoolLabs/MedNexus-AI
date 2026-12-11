"""Tests for retrieval: BM25 (S-M1), embeddings (S-M2) and the candidate pool (S-M3)."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src.retrieval import (
    BM25Retriever,
    EmbeddingRetriever,
    _e5_prefixes,
    CANDIDATE_COLUMNS,
    build_candidate_pool,
    check_coverage,
    filter_split,
    load_passages,
    load_queries,
    save_candidates,
    tokenize,
)

SAMPLE = Path(__file__).parent / "fixtures" / "passages_sample.jsonl"


@pytest.fixture(scope="module")
def retriever():
    return BM25Retriever(load_passages(SAMPLE))


# --- tokenize ---------------------------------------------------------------


def test_tokenize_lowercases_and_removes_accents():
    assert tokenize("Hypertension Artérielle") == ["hypertension", "arterielle"]


def test_tokenize_drops_stop_words_in_both_languages():
    assert tokenize("What are the symptoms of the flu?") == ["symptoms", "flu"]
    assert tokenize("Quels sont les symptômes de la grippe ?") == ["symptomes", "grippe"]


def test_tokenize_splits_french_elisions():
    assert tokenize("l'hypertension") == ["hypertension"]


def test_tokenize_keeps_single_digits():
    assert tokenize("type 2 diabetes") == ["type", "2", "diabetes"]


# --- load_passages ----------------------------------------------------------


def test_load_passages_reads_every_line_and_keeps_metadata():
    passages = load_passages(SAMPLE)
    assert len(passages) == 10
    assert passages[0]["passage_id"] == "tb-01-p1-0"
    assert passages[0]["page"] == 1
    assert passages[0]["url"] == "https://example.org/tb-01"


def test_load_passages_skips_blank_lines_and_builds_missing_ids(tmp_path):
    file = tmp_path / "passages.jsonl"
    file.write_text(
        json.dumps({"doc_id": "doc-7", "text": "Influenza vaccine"}) + "\n\n"
        + json.dumps({"text": "No document id"}) + "\n",
        encoding="utf-8",
    )
    passages = load_passages(file)
    assert [p["passage_id"] for p in passages] == ["doc-7-1", "p-3"]


@pytest.mark.parametrize(
    "line",
    ['{"passage_id": "x"}', '{"passage_id": "x", "text": "   "}', "not json", "[1, 2]"],
)
def test_load_passages_rejects_bad_lines_with_line_number(tmp_path, line):
    file = tmp_path / "passages.jsonl"
    file.write_text('{"text": "ok"}\n' + line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        load_passages(file)


# --- BM25Retriever ----------------------------------------------------------


# The 5 test questions of S-M1: English and French, one per topic.
@pytest.mark.parametrize(
    "query, expected_top1",
    [
        ("What are the symptoms of tuberculosis?", "tb-01-p1-0"),
        ("How is type 2 diabetes linked to body weight?", "diab-01-p1-1"),
        ("Comment réduire la tension artérielle ?", "hta-01-p2-0"),
        ("Is there a vaccine against influenza?", "flu-01-p2-0"),
        ("Quels sont les symptômes du syndrome des ovaires polykystiques ?", "pcos-01-p1-0"),
    ],
)
def test_search_five_questions_return_the_right_passage_first(retriever, query, expected_top1):
    assert retriever.search(query, k=5)[0]["passage_id"] == expected_top1


def test_search_returns_k_results_ranked_by_decreasing_score(retriever):
    results = retriever.search("diabetes insulin", k=4)
    assert [r["rank"] for r in results] == [1, 2, 3, 4]
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_search_returns_whole_corpus_when_k_is_larger(retriever):
    assert len(retriever.search("influenza", k=50)) == 10


def test_search_keeps_metadata_without_changing_the_corpus(retriever):
    result = retriever.search("tuberculosis antibiotics", k=1)[0]
    assert result["passage_id"] == "tb-01-p2-0"
    assert result["doc_id"] == "tb-01" and result["page"] == 2 and result["topic"] == "tb"
    assert "rank" not in retriever.passages[1] and "score" not in retriever.passages[1]


def test_search_with_only_stop_words_returns_nothing(retriever):
    assert retriever.search("what is the", k=5) == []


def test_search_rejects_k_below_one(retriever):
    with pytest.raises(ValueError):
        retriever.search("flu", k=0)


def test_retriever_rejects_an_empty_corpus():
    with pytest.raises(ValueError):
        BM25Retriever([])
    with pytest.raises(ValueError):
        BM25Retriever([{"passage_id": "x", "text": "the of and"}])


# --- EmbeddingRetriever (S-M2) ----------------------------------------------


class FakeEncoder:
    """Bag-of-words vectors: enough to test the retriever without downloading a model."""

    def __init__(self):
        self.vocabulary = {}
        self.calls = 0

    def encode(self, texts, normalize_embeddings=False, **_):
        self.calls += 1
        vectors = np.zeros((len(texts), 256), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                vectors[row, self.vocabulary.setdefault(token, len(self.vocabulary) % 256)] += 1
        if normalize_embeddings:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.where(norms == 0, 1, norms)
        return vectors


@pytest.fixture()
def embedder():
    return EmbeddingRetriever(load_passages(SAMPLE), model=FakeEncoder(), cache_dir=None)


def test_embeddings_are_unit_vectors_one_per_passage(embedder):
    assert embedder.embeddings.shape == (10, 256)
    assert np.allclose(np.linalg.norm(embedder.embeddings, axis=1), 1)


def test_embedding_search_returns_k_ranked_results(embedder):
    results = embedder.search("tuberculosis antibiotics treatment", k=3)
    assert results[0]["passage_id"] == "tb-01-p2-0"
    assert [r["rank"] for r in results] == [1, 2, 3]
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True) and scores[0] <= 1.0 + 1e-6


def test_embedding_search_with_empty_query_returns_nothing(embedder):
    assert embedder.search("   ", k=5) == []


def test_embedding_search_rejects_k_below_one(embedder):
    with pytest.raises(ValueError):
        embedder.search("flu", k=0)


def test_embeddings_are_cached_and_reused(tmp_path):
    passages = load_passages(SAMPLE)
    encoder = FakeEncoder()
    first = EmbeddingRetriever(passages, model=encoder, cache_dir=tmp_path)
    assert encoder.calls == 1 and len(list(tmp_path.glob("*.npy"))) == 1
    second = EmbeddingRetriever(passages, model=encoder, cache_dir=tmp_path)
    assert encoder.calls == 1  # loaded from the cache, not encoded again
    assert np.array_equal(first.embeddings, second.embeddings)


def test_embedding_cache_changes_when_a_passage_changes(tmp_path):
    passages = load_passages(SAMPLE)
    EmbeddingRetriever(passages, model=FakeEncoder(), cache_dir=tmp_path)
    passages[0] = {**passages[0], "text": "a corrected passage"}
    EmbeddingRetriever(passages, model=FakeEncoder(), cache_dir=tmp_path)
    assert len(list(tmp_path.glob("*.npy"))) == 2


def test_e5_models_get_query_and_passage_prefixes():
    assert _e5_prefixes("intfloat/multilingual-e5-small") == ("query: ", "passage: ")
    assert _e5_prefixes("paraphrase-multilingual-MiniLM-L12-v2") == ("", "")


def test_embedding_retriever_rejects_an_empty_corpus():
    with pytest.raises(ValueError):
        EmbeddingRetriever([], model=FakeEncoder(), cache_dir=None)


# --- candidate pool (S-M3) --------------------------------------------------


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def test_load_queries_reads_hajar_test_set_format(tmp_path):
    file = tmp_path / "test_questions.csv"
    write_csv(file, ["passage_id", "document_id", "topic", "question"], [
        ["tb-01-p1-0", "tb-01", "Tuberculose", "Quels sont les signes de la tuberculose ?"],
        ["flu-01-p2-0;flu-01-p1-0", "flu-01", "Grippe", "Le vaccin protège-t-il ?"],
    ])
    queries = load_queries(file)
    assert queries[0] == {"question_id": "q001", "question": "Quels sont les signes de la tuberculose ?",
                          "topic": "Tuberculose", "gold": ["tb-01-p1-0"]}
    assert queries[1]["gold"] == ["flu-01-p2-0", "flu-01-p1-0"]


def test_load_queries_keeps_a_given_question_id(tmp_path):
    file = tmp_path / "test_questions.csv"
    write_csv(file, ["question_id", "question"], [["T07", "grippe"]])
    assert load_queries(file)[0]["question_id"] == "T07"


def test_load_queries_rejects_duplicate_ids(tmp_path):
    file = tmp_path / "test_questions.csv"
    write_csv(file, ["question_id", "question"], [["T1", "grippe"], ["T1", "diabète"]])
    with pytest.raises(ValueError, match="unique"):
        load_queries(file)


def test_load_queries_rejects_a_file_without_questions(tmp_path):
    file = tmp_path / "bad.csv"
    write_csv(file, ["passage_id"], [["x"]])
    with pytest.raises(ValueError, match="question"):
        load_queries(file)


def test_filter_split_keeps_one_split():
    passages = [{"passage_id": "a", "text": "x", "split": "train"},
                {"passage_id": "b", "text": "y", "split": "test"}]
    assert [p["passage_id"] for p in filter_split(passages, "test")] == ["b"]
    with pytest.raises(ValueError, match="no passage"):
        filter_split(passages, "val")
    with pytest.raises(ValueError, match="no 'split' field"):
        filter_split([{"passage_id": "a", "text": "x"}], "test")


QUERIES = [
    {"question_id": "q1", "question": "tuberculosis symptoms", "topic": "TB", "gold": ["tb-01-p1-0"]},
    {"question_id": "q2", "question": "influenza vaccine", "topic": "Flu", "gold": ["flu-01-p2-0"]},
]


def test_pool_has_the_same_top_k_for_both_methods(retriever, embedder):
    rows = build_candidate_pool(QUERIES, [retriever, embedder], k=4)
    assert len(rows) == 2 * 2 * 4
    for question_id in ("q1", "q2"):
        for method in ("BM25", "embedding"):
            ranks = [r["retrieval_rank"] for r in rows
                     if r["question_id"] == question_id and r["retrieval_method"] == method]
            assert ranks == [1, 2, 3, 4]
    assert check_coverage(rows, QUERIES, ["BM25", "embedding"], 4) == []


def test_pool_rows_have_the_columns_hajar_asked_for(retriever):
    first = build_candidate_pool(QUERIES[:1], [retriever], k=2)[0]
    assert list(first) == CANDIDATE_COLUMNS
    assert first["question"] == "tuberculosis symptoms" and first["topic"] == "TB"
    assert first["retrieval_method"] == "BM25" and first["retrieval_rank"] == 1
    assert first["passage_id"] == "tb-01-p1-0" and first["document_id"] == "tb-01"
    assert first["passage_topic"] == "tb" and first["passage_text"].startswith("Tuberculosis")
    assert first["gold_passage_id"] == "tb-01-p1-0" and first["is_gold"] == 1 and first["n_gold"] == 1


def test_pool_without_labels_leaves_gold_columns_empty(retriever):
    rows = build_candidate_pool([{"question_id": "q1", "question": "flu"}], [retriever], k=2)
    assert [(r["is_gold"], r["n_gold"], r["gold_passage_id"]) for r in rows] == [("", "", "")] * 2


def test_coverage_reports_missing_and_short_questions(retriever):
    queries = QUERIES + [{"question_id": "q3", "question": "what is the", "gold": []}]
    rows = build_candidate_pool(queries, [retriever], k=20)  # the corpus has only 10 passages
    problems = check_coverage(rows, queries, ["BM25"], 20)
    assert "q1 / BM25: 10 candidates instead of 20" in problems
    assert "q3 / BM25: 0 candidates instead of 20" in problems


def test_saved_pool_can_be_read_back(tmp_path, retriever):
    rows = build_candidate_pool([{"question_id": "q1", "question": "diabète insuline", "gold": ["diab-01-p1-0"]}],
                                [retriever], k=3)
    path = tmp_path / "out" / "candidates.csv"
    save_candidates(rows, path)
    with open(path, encoding="utf-8-sig", newline="") as handle:
        read = list(csv.DictReader(handle))
    assert len(read) == 3 and read[0]["question"] == "diabète insuline"
