"""Retrieval for MedNexus-AI.

- S-M1: BM25 retrieval (`BM25Retriever`).
- S-M2: embedding retrieval with a multilingual sentence-transformers model (`EmbeddingRetriever`).
- S-M3: shared candidate pool, the same top-k for both methods (`build_candidate_pool`).

Passages come from document preparation (Rim) as a JSONL file, one passage per line.
Only "text" is required. "passage_id" is used when present; every other field
(document_id, page, topic, url, language, ...) is kept and returned with each result.

Command line:
    python -m src.retrieval search data/processed/passages.jsonl "Comment réduire la tension ?" --method bm25 --k 5
    python -m src.retrieval pool data/splits/passages_split.jsonl test_questions.csv --split test --k 20 --out data/candidates/test_candidates.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

# Small French + English stop word list. The fact sheets mix both languages, and these
# words carry no topic, so removing them keeps BM25 scores focused on medical terms.
STOPWORDS = frozenset(
    """
    a an and are as at be by can do does for from has have how i if in into is it its
    of on or should that the their them there these they this to was were what when
    where which who why will with you your
    au aux avec ce ces cette comment dans de des du elle en est et etre il ils je la le
    les leur leurs mais ne ni nous on ou par pas plus pour quand que quel quelle quels
    quelles qui sa se ses son sont sur un une vos votre vous
    """.split()
)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

# Multilingual (the fact sheets are in French), trained for retrieval, and it reads up to
# 512 tokens, so a 250-word passage is not cut. E5 models expect "query: " / "passage: ".
DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
DEFAULT_CACHE_DIR = Path("data/cache/embeddings")


# --- passages ---------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    """Lower-case, remove accents, split on non-alphanumeric characters, drop stop words.

    Single letters are dropped (French elisions such as the "l" in "l'hypertension"),
    but single digits are kept, because "type 1" and "type 2" diabetes must stay apart.
    """
    normalized = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return [
        token
        for token in _TOKEN_PATTERN.findall(without_accents)
        if token not in STOPWORDS and (len(token) > 1 or token.isdigit())
    ]


def load_passages(path: str | Path) -> list[dict]:
    """Read passages from a JSONL file. Blank lines are skipped.

    Raises ValueError, with the line number, for invalid JSON or a missing/empty "text".
    A passage without "passage_id" gets one built from its doc_id (or "p") and line number.
    """
    passages = []
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                passage = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}, line {line_number}: invalid JSON ({error.msg})") from error
            if not isinstance(passage, dict) or not str(passage.get("text") or "").strip():
                raise ValueError(f"{path}, line {line_number}: passage has no 'text'")
            if not passage.get("passage_id"):
                passage["passage_id"] = f"{passage.get('doc_id', 'p')}-{line_number}"
            passages.append(passage)
    return passages


def _top_k(passages: list[dict], scores: np.ndarray, k: int) -> list[dict]:
    """The k best passages, best first, as copies with "rank" (1 = best) and "score".

    Stable sort: equal scores keep the corpus order, so results are reproducible.
    """
    order = np.argsort(-scores, kind="stable")[:k]
    return [
        {**passages[index], "rank": rank, "score": float(scores[index])}
        for rank, index in enumerate(order, start=1)
    ]


# --- S-M1: BM25 -------------------------------------------------------------


class BM25Retriever:
    """BM25 (Okapi) index over a list of passages."""

    name = "BM25"  # value of the retrieval_method column

    def __init__(self, passages: list[dict], k1: float = 1.5, b: float = 0.75):
        if not passages:
            raise ValueError("cannot build a BM25 index without passages")
        tokenized = [tokenize(passage["text"]) for passage in passages]
        if not any(tokenized):
            raise ValueError("no passage contains an indexable word")
        self.passages = passages
        self._bm25 = BM25Okapi(tokenized, k1=k1, b=b)

    def search(self, query: str, k: int = 10) -> list[dict]:
        """Return the top-k passages for a query, best first.

        Fewer than k results are returned only when the corpus has fewer than k passages,
        so both retrieval methods can share a candidate pool of the same size (task S-M3).
        A query with no indexable word returns an empty list.
        """
        if k < 1:
            raise ValueError("k must be at least 1")
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        return _top_k(self.passages, self._bm25.get_scores(query_tokens), k)


# --- S-M2: embeddings -------------------------------------------------------


def _e5_prefixes(model_name: str) -> tuple[str, str]:
    """E5 models were trained with "query: " / "passage: " in front of the text."""
    if "e5" in model_name.lower():
        return "query: ", "passage: "
    return "", ""


class EmbeddingRetriever:
    """Dense retrieval: cosine similarity between the question and passage embeddings.

    `model` is a sentence-transformers model name, or any object with an
    `encode(texts, ...)` method (the tests pass a small fake one).
    Passage embeddings are saved in `cache_dir` and reused while the passages and the
    model do not change, so the corpus is encoded only once.
    """

    name = "embedding"  # value of the retrieval_method column

    def __init__(
        self,
        passages: list[dict],
        model: str | object = DEFAULT_EMBEDDING_MODEL,
        cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
        batch_size: int = 32,
    ):
        if not passages:
            raise ValueError("cannot build an embedding index without passages")
        self.passages = passages
        self.model_name = model if isinstance(model, str) else type(model).__name__
        if isinstance(model, str):
            from sentence_transformers import SentenceTransformer  # slow import, only when needed

            model = SentenceTransformer(model, device="cpu")
        self._model = model
        self._query_prefix, self._passage_prefix = _e5_prefixes(self.model_name)
        self._batch_size = batch_size
        self.embeddings = self._passage_embeddings(cache_dir)

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,  # unit vectors: the dot product is the cosine
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 100,
        )
        return np.asarray(vectors, dtype=np.float32)

    def _cache_path(self, cache_dir: Path) -> Path:
        digest = hashlib.sha256(self.model_name.encode("utf-8"))
        for passage in self.passages:
            digest.update(f"\x00{passage['passage_id']}\x00{passage['text']}".encode("utf-8"))
        safe_name = re.sub(r"[^A-Za-z0-9]+", "-", self.model_name).strip("-")
        return cache_dir / f"{safe_name}-{digest.hexdigest()[:16]}.npy"

    def _passage_embeddings(self, cache_dir: str | Path | None) -> np.ndarray:
        path = self._cache_path(Path(cache_dir)) if cache_dir is not None else None
        if path is not None and path.exists():
            return np.load(path)
        embeddings = self._encode([self._passage_prefix + p["text"] for p in self.passages])
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, embeddings)
        return embeddings

    def search(self, query: str, k: int = 10) -> list[dict]:
        """Return the top-k passages for a query, best first (score = cosine similarity).

        Like BM25, always k passages (or the whole corpus if smaller); an empty query
        returns an empty list.
        """
        if k < 1:
            raise ValueError("k must be at least 1")
        if not query.strip():
            return []
        query_vector = self._encode([self._query_prefix + query])[0]
        return _top_k(self.passages, self.embeddings @ query_vector, k)


# --- S-M3: shared candidate pool -------------------------------------------

# Column names agreed with Hajar, who annotates the candidates, and Chaima, who reranks them.
CANDIDATE_COLUMNS = [
    "question_id", "question", "topic", "retrieval_method", "retrieval_rank", "retrieval_score",
    "passage_id", "document_id", "passage_topic", "gold_passage_id", "is_gold", "n_gold",
    "passage_text",
]


def filter_split(passages: list[dict], split: str) -> list[dict]:
    """Keep the passages of one split ("train", "val" or "test") of Hajar's passages_split.jsonl."""
    if any("split" not in passage for passage in passages):
        raise ValueError("these passages have no 'split' field: use data/splits/passages_split.jsonl")
    kept = [passage for passage in passages if passage["split"] == split]
    if not kept:
        raise ValueError(f"no passage in split '{split}'")
    return kept


def load_queries(
    path: str | Path, question_column: str = "question", gold_column: str = "passage_id"
) -> list[dict]:
    """Read questions from a CSV file, such as Hajar's frozen test set
    (columns: passage_id, document_id, topic, question).

    Each query gets "question_id" (the CSV's question_id, query_id or qid column, else
    q001, q002...), "topic", and "gold": the passage ids of the gold column, split on ";"
    (an empty list when the file has no labels).
    """
    queries = []
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if question_column not in (reader.fieldnames or []):
            raise ValueError(f"{path}: no '{question_column}' column")
        for number, row in enumerate(reader, start=1):
            question = (row.get(question_column) or "").strip()
            if not question:
                raise ValueError(f"{path}, row {number}: empty question")
            gold = [p.strip() for p in (row.get(gold_column) or "").split(";") if p.strip()]
            question_id = row.get("question_id") or row.get("query_id") or row.get("qid") or f"q{number:03d}"
            queries.append({"question_id": question_id, "question": question,
                            "topic": (row.get("topic") or "").strip(), "gold": gold})
    ids = [query["question_id"] for query in queries]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: question ids are not unique")
    return queries


def build_candidate_pool(queries: list[dict], retrievers: list, k: int = 20) -> list[dict]:
    """Search every query with every retriever, keeping the same top-k for each method.

    One row per (question, method, rank). "is_gold" is 1 when the passage is one of the
    question's gold passages, 0 otherwise, and empty when the queries have no labels.
    """
    rows = []
    for query in queries:
        gold = query.get("gold") or []
        for retriever in retrievers:
            for result in retriever.search(query["question"], k=k):
                rows.append({
                    "question_id": query["question_id"],
                    "question": query["question"],
                    "topic": query.get("topic", ""),
                    "retrieval_method": retriever.name,
                    "retrieval_rank": result["rank"],
                    "retrieval_score": round(result["score"], 6),
                    "passage_id": result["passage_id"],
                    "document_id": result.get("document_id") or result.get("doc_id", ""),
                    "passage_topic": result.get("topic", ""),
                    "gold_passage_id": ";".join(gold),
                    "is_gold": int(result["passage_id"] in gold) if gold else "",
                    "n_gold": len(gold) if gold else "",
                    "passage_text": result["text"],
                })
    return rows


def check_coverage(rows: list[dict], queries: list[dict], methods: list[str], k: int) -> list[str]:
    """Problems that would make the pool incomplete: a question missing for a method,
    or fewer than k candidates. An empty list means every question is fully covered."""
    counts: dict[tuple[str, str], int] = {}
    for row in rows:
        key = (row["question_id"], row["retrieval_method"])
        counts[key] = counts.get(key, 0) + 1
    problems = []
    for query in queries:
        for method in methods:
            found = counts.get((query["question_id"], method), 0)
            if found < k:
                problems.append(f"{query['question_id']} / {method}: {found} candidates instead of {k}")
    return problems


def save_candidates(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: Excel then shows the French accents correctly when the file is opened directly.
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CANDIDATE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


# --- command line -----------------------------------------------------------


def _make_retrievers(passages: list[dict], methods: list[str], model: str) -> list:
    makers = {
        "bm25": lambda: BM25Retriever(passages),
        "embeddings": lambda: EmbeddingRetriever(passages, model=model),
    }
    return [makers[method]() for method in methods]


def main() -> None:
    parser = argparse.ArgumentParser(description="MedNexus-AI retrieval (BM25 and embeddings).")
    commands = parser.add_subparsers(dest="command", required=True)

    search = commands.add_parser("search", help="search one question")
    search.add_argument("passages", help="JSONL file of passages")
    search.add_argument("query", help="question to search for")
    search.add_argument("--method", choices=["bm25", "embeddings"], default="bm25")
    search.add_argument("--k", type=int, default=5)
    search.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)

    pool = commands.add_parser("pool", help="build the shared candidate pool for a CSV of questions")
    pool.add_argument("passages", help="JSONL file of passages")
    pool.add_argument("queries", help="CSV with a 'question' column (and 'passage_id' labels)")
    pool.add_argument("--k", type=int, default=20)
    pool.add_argument("--out", default="data/candidates/candidates.csv")
    pool.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    pool.add_argument("--split", choices=["train", "val", "test"],
                      help="search only this split of passages_split.jsonl (the test set uses 'test')")

    args = parser.parse_args()
    passages = load_passages(args.passages)

    if args.command == "search":
        retriever = _make_retrievers(passages, [args.method], args.model)[0]
        results = retriever.search(args.query, k=args.k)
        if args.method == "bm25" and (not results or results[0]["score"] <= 0):
            # BM25 only matches words: a French query on English passages scores 0 everywhere,
            # and the order shown below is then just the corpus order.
            print("No passage shares a word with the query (all scores are 0).")
        for result in results:
            # Rim's passages use "document_id"; "doc_id" is kept for older files.
            document = result.get("document_id") or result.get("doc_id", "?")
            source = f"{document} p.{result.get('page', '?')}"
            print(f"{result['rank']:>2}. [{result['score']:.3f}] {result['passage_id']} ({source})")
            print(f"    {result['text'][:160]}")
    else:
        if args.split:
            passages = filter_split(passages, args.split)
        queries = load_queries(args.queries)
        if args.split:
            # The gold passages must be searchable, otherwise they can never be retrieved.
            searchable = {passage["passage_id"] for passage in passages}
            missing = sorted({g for query in queries for g in query["gold"]} - searchable)
            if missing:
                raise SystemExit(f"gold passages outside the '{args.split}' split: {missing}")
        retrievers = _make_retrievers(passages, ["bm25", "embeddings"], args.model)
        rows = build_candidate_pool(queries, retrievers, k=args.k)
        save_candidates(rows, args.out)
        print(f"{len(passages)} passages searched, {len(queries)} questions x {len(retrievers)} methods "
              f"x top-{args.k}: {len(rows)} rows saved to {args.out}")
        problems = check_coverage(rows, queries, [r.name for r in retrievers], args.k)
        print("Coverage: every question has its candidates for every method." if not problems
              else "Coverage problems:\n  " + "\n  ".join(problems))


if __name__ == "__main__":
    main()
