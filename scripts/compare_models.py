"""Compares embedding models and search modes on a small development set.

Usage:
    python scripts/embed_index.py --model minilm        # build the index of each candidate first
    python scripts/compare_models.py --models e5-base minilm

Metrics:
    hit@k : share of questions with at least one relevant chunk in the top k
    MRR   : mean of 1 / rank of the first relevant chunk (0 if there is none)

With only 12 questions, a single one moves hit@k by 8 points, so this is a quick signal for
choosing a model. The main results come from evaluate_retrieval.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from search import Hit, Searcher
from text_norm import fold

ROOT = Path(__file__).resolve().parent.parent
DEV_QUESTIONS = ROOT / "data" / "eval" / "dev_questions.jsonl"
MODES = ["bm25", "dense", "hybrid"]


def load_questions() -> list[dict]:
    with DEV_QUESTIONS.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def is_relevant(hit: Hit, question: dict) -> bool:
    """Right bank, right document and all expected terms in the text.

    A rule instead of chunk ids keeps the set valid when chunking changes. It is a rough one: a
    chunk that mentions a term does not necessarily answer the question.
    """
    c = hit.chunk
    text = fold(c["text"])
    return (c["bank"] == question["bank"]
            and (question["source"] is None or question["source"] in c["source_file"])
            and all(term in text for term in question["must"]))


def first_relevant_rank(hits: list[Hit], question: dict) -> int | None:
    """Rank of the first relevant hit, starting at 1; None if there is none."""
    for rank, hit in enumerate(hits, start=1):
        if is_relevant(hit, question):
            return rank
    return None


def evaluate(searcher: Searcher, questions: list[dict], mode: str, k: int) -> dict:
    """Mean hit@k and MRR of one search mode over all questions."""
    reciprocal_ranks, misses = [], []
    for question in questions:
        rank = first_relevant_rank(searcher.search(question["q"], k=k, mode=mode), question)
        reciprocal_ranks.append(1 / rank if rank else 0.0)
        if rank is None:
            misses.append(question["q"])
    n = len(questions)
    return {"hit@k": (n - len(misses)) / n, "mrr": sum(reciprocal_ranks) / n, "misses": misses}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compares embedding models and search modes.")
    parser.add_argument("--models", nargs="+", default=["e5-base"])
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()
    questions = load_questions()

    results = []
    for n, model_name in enumerate(args.models):
        searcher = Searcher(model_name)
        for mode in MODES:
            if mode == "bm25" and n > 0:      # bm25 does not depend on the model
                continue
            label = "-" if mode == "bm25" else model_name
            results.append((label, mode, evaluate(searcher, questions, mode, args.k)))

    print(f"\n| model | mode | hit@{args.k} | MRR |\n|---|---|---|---|")
    for label, mode, r in results:
        print(f"| {label} | {mode} | {r['hit@k']:.2f} | {r['mrr']:.2f} |")
    for label, mode, r in results:
        for q in r["misses"]:
            print(f"missed [{label} {mode}]: {q}")


if __name__ == "__main__":
    main()
