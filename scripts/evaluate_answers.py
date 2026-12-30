"""Measures the LLM's answers on the 35-question test set.

Usage:
    python scripts/evaluate_answers.py --run qwen --model qwen3:4b-instruct --prompt ilk
    python scripts/evaluate_answers.py --run qwen --report    # score table from the grades

Code alone cannot judge a free-text answer, so there are two steps:
  1. Answers are written to data/eval/answers_<run>.jsonl (an interrupted run resumes).
  2. Each answer is compared with the source and graded in data/eval/grades_<run>.json:
       dogru  = correct, with the important conditions
       eksik  = incomplete: not wrong, but a condition is missing
       yanlis = wrong or made up
       yok    = said "not in the documents" although the answer was there
     For the unanswerable questions (T31-T35), saying so is correct and graded dogru.

The report separates the questions where search found the right text from those where it did
not, so that search errors are not blamed on the model.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter

from answer import OLLAMA_MODEL, answer_question
from evaluate_retrieval import ROOT, is_relevant, load_questions
from search import DEFAULT_MODE, MODES, Searcher

EVAL_DIR = ROOT / "data" / "eval"
GRADES = ["dogru", "eksik", "yanlis", "yok"]


def load_answers(run: str) -> list[dict]:
    path = EVAL_DIR / f"answers_{run}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def run_exam(run: str, model: str, prompt: str, mode: str, k: int) -> None:
    done = {a["id"] for a in load_answers(run)}
    searcher = Searcher()
    with (EVAL_DIR / f"answers_{run}.jsonl").open("a", encoding="utf-8") as f:
        for q in load_questions():
            if q["id"] in done:
                continue
            hits = searcher.search(q["q"], k=k, mode=mode)
            start = time.time()
            answer = answer_question(q["q"], hits, model=model, prompt=prompt)
            record = {
                "id": q["id"], "model": model, "prompt": prompt, "search": mode, "q": q["q"], "answer": answer.text,
                "found": any(is_relevant(h.chunk, q) for h in hits),
                "retrieved": [h.chunk["id"] for h in hits],
                "cited": [c.hit.chunk["id"] for c in answer.citations],
                "warnings": answer.warnings, "seconds": round(time.time() - start, 1),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{q['id']} {record['seconds']} s", flush=True)


def report(run: str) -> None:
    answers = load_answers(run)
    grades = json.loads((EVAL_DIR / f"grades_{run}.json").read_text(encoding="utf-8"))
    types = {q["id"]: q["type"] for q in load_questions()}
    groups = {
        "search found it": [a for a in answers if a["found"]],
        "search missed it": [a for a in answers if not a["found"] and types[a["id"]] != "cevapsiz"],
        "unanswerable": [a for a in answers if types[a["id"]] == "cevapsiz"],
        "total": answers,
    }
    print("| group | questions | " + " | ".join(GRADES) + " |\n" + "|---" * (len(GRADES) + 2) + "|")
    for name, group in groups.items():
        counts = Counter(grades[a["id"]]["grade"] for a in group)
        print(f"| {name} | {len(group)} | " + " | ".join(str(counts[g]) for g in GRADES) + " |")

    wrong = [a for a in answers if grades[a["id"]]["grade"] == "yanlis"]
    print(f"\nThe automatic check warned about {sum(bool(a['warnings']) for a in wrong)} of {len(wrong)} "
          f"wrong answers and {sum(bool(a['warnings']) for a in answers if a not in wrong)} of "
          f"{len(answers) - len(wrong)} other answers.")
    for a in answers:
        g = grades[a["id"]]
        if g["grade"] != "dogru":
            print(f"{a['id']} {g['grade']:7}{g['note']}  ({a['q']})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Measures the LLM's answers on the test set.")
    parser.add_argument("--run", required=True, help="name of the run, e.g. qwen")
    parser.add_argument("--model", default=OLLAMA_MODEL, help="Ollama model name")
    parser.add_argument("--prompt", choices=["ilk", "kanit"], default="ilk")
    parser.add_argument("--mode", choices=MODES, default=DEFAULT_MODE, help="search mode")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        report(args.run)
    else:
        run_exam(args.run, args.model, args.prompt, args.mode, args.k)


if __name__ == "__main__":
    main()
