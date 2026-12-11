"""Retrieval evaluation for MedNexus-AI (task S-M4).

Reads the shared candidate pool (task S-M3) and compares BM25 and embeddings in one table:
Recall@k for each k, and MRR. With one gold passage per question (Hajar's frozen test
set), Recall@1 is the Precision@1 that the assignment asks for.

Command line:
    python -m src.retrieval_evaluation data/candidates/test_candidates.csv --out results/retrieval_metrics.csv
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

DEFAULT_KS = (1, 5, 10, 20)


def load_candidates(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def evaluate(rows: list[dict], ks: tuple[int, ...] = DEFAULT_KS) -> list[dict]:
    """One result row per method: number of questions, Recall@k for each k, MRR.

    Recall@k of a question = gold passages found in the top k / gold passages.
    MRR = mean of 1 / rank of the first gold passage (0 when none is retrieved).
    A k larger than the pool depth is refused: the pool cannot tell what is beyond it.
    """
    if not rows:
        raise ValueError("no candidates to evaluate")
    if any(str(row.get("is_gold", "")).strip() == "" for row in rows):
        raise ValueError("the candidates have no gold labels: build the pool from a labelled test set")

    # method -> question -> (number of gold passages, ranks where a gold passage was found)
    found: dict[str, dict[str, tuple[int, list[int]]]] = defaultdict(dict)
    depth = 0
    for row in rows:
        rank = int(row["retrieval_rank"])
        depth = max(depth, rank)
        n_gold, ranks = found[row["retrieval_method"]].setdefault(row["question_id"], (int(row["n_gold"]), []))
        if int(row["is_gold"]) == 1:
            ranks.append(rank)

    too_deep = [k for k in ks if k > depth]
    if too_deep:
        raise ValueError(f"k={too_deep} is larger than the candidate pool (top-{depth})")

    table = []
    for method, queries in found.items():
        result = {"method": method, "questions": len(queries)}
        for k in ks:
            recalls = [sum(r <= k for r in ranks) / n for n, ranks in queries.values()]
            result[f"recall@{k}"] = sum(recalls) / len(recalls)
        result["mrr"] = sum(1 / min(ranks) if ranks else 0.0 for _, ranks in queries.values()) / len(queries)
        table.append(result)
    return table


def to_markdown(table: list[dict]) -> str:
    columns = list(table[0])
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in table:
        cells = [f"{row[c]:.3f}" if isinstance(row[c], float) else str(row[c]) for c in columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save_table(table: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        for row in table:
            writer.writerow({c: round(v, 4) if isinstance(v, float) else v for c, v in row.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description="Recall@k and MRR of BM25 and embeddings.")
    parser.add_argument("candidates", help="candidate pool CSV from 'python -m src.retrieval pool'")
    parser.add_argument("--k", type=int, nargs="+", default=list(DEFAULT_KS))
    parser.add_argument("--out", default="results/retrieval_metrics.csv")
    args = parser.parse_args()

    table = evaluate(load_candidates(args.candidates), tuple(args.k))
    save_table(table, args.out)
    print(to_markdown(table))
    print(f"\nSaved to {args.out}. With one gold passage per question, recall@1 = Precision@1.")


if __name__ == "__main__":
    main()
