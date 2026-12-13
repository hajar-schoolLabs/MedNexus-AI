"""Evaluation (task C-M1): P@1, Hit@k (Recall@k), MRR and nDCG@10 of BM25, embeddings and the
reranker, on the 50 annotated test questions. All systems use the same candidate pool."""
import numpy as np
import pandas as pd

BASELINES = ["BM25", "Embedding"]
SYSTEMS = BASELINES + ["BM25 + reranker", "Embedding + reranker", "Union + reranker"]


def load_pool(path):
    return pd.read_csv(path, encoding="utf-8-sig")


def load_annotations(path):
    try:
        ann = pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:          # the v0 annotation file of the repo is DOS-encoded (cp850)
        ann = pd.read_csv(path, encoding="cp850")
    ann = ann.rename(columns={"your_final_relevance": "relevant"})
    return ann[["question_id", "passage_id", "relevant"]]


def add_labels(pool, annotations):
    """Attach the manual label of every pair; stop if a pair has no label."""
    df = pool.merge(annotations, on=["question_id", "passage_id"], how="left",
                    validate="one_to_one")
    missing = int(df["relevant"].isna().sum())
    if missing:
        raise ValueError(f"{missing} candidate pairs have no manual label")
    df["relevant"] = df["relevant"].astype(int)
    return df


def rank_lists(df, system, k=20):
    """Ranked candidates of each question for one system: {question_id: DataFrame}."""
    if system.startswith("BM25"):
        sub, base = df[df["bm25_rank"] <= k], "bm25_rank"
    elif system.startswith("Embedding"):
        sub, base = df[df["embedding_rank"] <= k], "embedding_rank"
    elif system == "Union + reranker":
        sub, base = df[(df["bm25_rank"] <= k) | (df["embedding_rank"] <= k)], "best_retrieval_rank"
    else:
        raise ValueError(f"unknown system: {system}")
    if system.endswith("reranker"):
        sub = sub.sort_values(["question_id", "reranker_score", base],
                              ascending=[True, False, True])
    else:
        sub = sub.sort_values(["question_id", base])
    return {q: group for q, group in sub.groupby("question_id", sort=False)}


def metrics_for(labels, n_relevant, ks=(1, 5, 10, 20)):
    """Metrics of one ranked list of 0/1 labels."""
    labels = np.asarray(labels, dtype=float)
    out = {"P@1": float(labels[:1].sum() > 0)}
    for k in ks:
        out[f"Hit@{k}"] = float(labels[:k].sum() > 0)
    hits = np.flatnonzero(labels)
    out["MRR"] = 1.0 / (hits[0] + 1) if len(hits) else 0.0
    top = labels[:10]
    dcg = float((top / np.log2(np.arange(2, len(top) + 2))).sum())
    n_ideal = min(int(n_relevant), 10)
    idcg = float((1.0 / np.log2(np.arange(2, n_ideal + 2))).sum())
    out["nDCG@10"] = dcg / idcg if idcg else 0.0
    return out


def evaluate(df, systems=SYSTEMS, label="relevant", k=20):
    """Mean metrics per system, and the metrics of every question."""
    n_relevant = df.groupby("question_id")[label].sum()
    questions = sorted(df["question_id"].unique())
    rows = []
    for system in systems:
        lists = rank_lists(df, system, k)
        for q in questions:
            labels = lists[q][label].tolist() if q in lists else []
            rows.append({"system": system, "question_id": q,
                         **metrics_for(labels, n_relevant[q])})
    per_question = pd.DataFrame(rows)
    table = per_question.groupby("system", sort=False).mean(numeric_only=True).round(3)
    return table, per_question


def compare(per_question, a, b, metric="P@1"):
    """How many questions system b wins, loses and ties against system a."""
    x = per_question[per_question["system"] == a].set_index("question_id")[metric]
    y = per_question[per_question["system"] == b].set_index("question_id")[metric]
    return {"better": int((y > x).sum()), "worse": int((y < x).sum()),
            "same": int((y == x).sum())}
