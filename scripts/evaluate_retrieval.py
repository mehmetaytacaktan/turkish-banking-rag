"""Measures search quality on the labelled test set.

Usage:
    python scripts/evaluate_retrieval.py            # print the result tables
    python scripts/evaluate_retrieval.py --review   # rebuild the answer key review sheet

Labels: the "evidence" field holds the exact source text that contains the answer. A hit is
relevant if it comes from the right bank and contains that text. Using text instead of chunk
ids keeps the labels valid when chunking changes.

Metrics: hit@k = is the answer in the top k; MRR = mean of 1 / rank of the first correct hit,
within the top 10. Question types: ucret = fee, sozlesme = contract, cevapsiz = not answerable
from the documents. The last group is only used in evaluate_answers.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from embed_index import load_chunks
from search import MODES, Searcher
from text_norm import fold

ROOT = Path(__file__).resolve().parent.parent
TEST_FILE = ROOT / "data" / "eval" / "test_questions.jsonl"
REVIEW_FILE = ROOT / "data" / "eval" / "review.md"
CUTOFFS = [1, 3, 5, 10]


def load_questions() -> list[dict]:
    with TEST_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize(text: str) -> str:
    """Makes matching independent of line breaks and letter case."""
    return " ".join(fold(text).split())


def is_relevant(chunk: dict, question: dict) -> bool:
    if chunk["bank"] != question["bank"]:
        return False
    text = normalize(chunk["text"])
    return any(normalize(e) in text for e in question["evidence"])


def check_labels(questions: list[dict], chunks: list[dict]) -> None:
    """Evidence that is in no chunk would make search look worse than it is."""
    broken = [q["id"] for q in questions if not any(is_relevant(c, q) for c in chunks)]
    if broken:
        raise ValueError(f"Questions whose evidence is in no chunk: {broken}")


def first_rank(searcher: Searcher, question: dict, mode: str) -> int | None:
    hits = searcher.search(question["q"], k=max(CUTOFFS), mode=mode)
    return next((n for n, h in enumerate(hits, 1) if is_relevant(h.chunk, question)), None)


def summarize(ranks: list[int | None]) -> list[float]:
    hits = [sum(r is not None and r <= k for r in ranks) / len(ranks) for k in CUTOFFS]
    return hits + [sum(1 / r for r in ranks if r) / len(ranks)]


def print_table(title: str, rows: dict[str, list[int | None]]) -> None:
    print(f"\n{title}\n| mode | " + " | ".join(f"hit@{k}" for k in CUTOFFS) + " | MRR |")
    print("|---" * (len(CUTOFFS) + 2) + "|")
    for name, ranks in rows.items():
        print(f"| {name} | " + " | ".join(f"{v:.2f}" for v in summarize(ranks)) + " |")


def write_review(questions: list[dict], chunks: list[dict]) -> None:
    """Writes each question, its answer and the source passage side by side (in Turkish)."""
    lines = ["# Test soruları kontrol listesi", "",
             "Her soruda bak: soru doğal mı, cevap alıntıyla uyuşuyor mu?", ""]
    for q in questions:
        lines += [f"## {q['id']} ({q['bank'] or 'kapsam dışı banka'}, {q['type']})", "",
                  f"**Soru:** {q['q']}", ""]
        sources = [c for c in chunks if is_relevant(c, q)]
        if not sources:
            lines += ["**Beklenen:** Dokümanlarda yok, sistem \"bilmiyorum\" demeli.", ""]
            continue
        c = sources[0]
        text = " ".join(c["text"].split())
        pos = min(p for e in q["evidence"]
                  if (p := fold(text).find(normalize(e))) >= 0)
        page = f", sayfa {c['page_start']}" if c["page_start"] else ""
        lines += [f"**Cevap:** {q['answer']}", "",
                  f"> …{text[max(0, pos - 100):pos + 350]}…", "",
                  f"Kaynak: `{c['source_file']}`{page} ({len(sources)} parçada geçiyor)", ""]
    REVIEW_FILE.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {REVIEW_FILE.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Measures search quality on the test set.")
    parser.add_argument("--model", default="e5-base")
    parser.add_argument("--review", action="store_true", help="only write the review sheet")
    args = parser.parse_args()

    questions = load_questions()
    answerable = [q for q in questions if q["evidence"]]
    chunks = load_chunks()
    check_labels(answerable, chunks)
    if args.review:
        write_review(questions, chunks)
        return

    searcher = Searcher(args.model)
    ranks = {mode: [first_rank(searcher, q, mode) for q in answerable] for mode in MODES}

    print_table(f"All questions ({len(answerable)})", ranks)
    for qtype in ("ucret", "sozlesme"):
        keep = [i for i, q in enumerate(answerable) if q["type"] == qtype]
        print_table(f"{qtype} ({len(keep)})", {m: [r[i] for i in keep] for m, r in ranks.items()})

    print("\nRank per question (- = not in the top 10)")
    for i, q in enumerate(answerable):
        print(f"{q['id']} " + " ".join(f"{m}={ranks[m][i] or '-'}" for m in MODES) + f"  {q['q']}")


if __name__ == "__main__":
    main()
