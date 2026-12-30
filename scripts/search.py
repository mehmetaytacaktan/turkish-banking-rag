"""Hybrid search (BM25 keywords + embeddings) with an optional reranking step.

Usage:
    python scripts/search.py "Garanti'de EFT ücreti ne kadar?"
    python scripts/search.py "kredi kartı gecikme faizi" --bank akbank --mode dense -k 3

Why hybrid?
  - BM25 catches exact terms and numbers ("EFT", "BSMV", "%15", "8.300 TL"), where embedding
    models are weak.
  - Embeddings catch meaning: "geç ödeme" (late payment) finds "temerrüt" (default).
  The two rankings are merged with Reciprocal Rank Fusion. It uses ranks instead of scores
  because the score scales differ: score = sum of 1 / (60 + rank).
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from embed_index import DEFAULT_MODEL, INDEX_DIR, MODELS, load_chunks, load_model
from rerank import RERANK_CANDIDATES, Reranker
from text_norm import fold, tokenize

MODES = ["bm25", "dense", "hybrid", "rerank"]
DEFAULT_MODE = "rerank"   # chosen on the test set: hit@5 0.83 -> 0.90, MRR 0.68 -> 0.79 (~2 s per question)
RRF_K = 60            # standard value from Cormack et al. (2009)
CANDIDATES = 50       # candidates taken from each method

# A bank named in the question limits the results to that bank. Otherwise a question about
# Garanti's EFT fee would also return the EFT rows of the other banks.
BANK_ALIASES = {
    "akbank": ["akbank"],
    "garanti": ["garanti"],
    "isbank": ["is bankasi", "isbank", "is bank", "turkiye is", "iscep"],
    "yapikredi": ["yapi kredi", "yapikredi", "ykb"],
}


@dataclass
class Hit:
    chunk: dict
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None


def detect_banks(query: str) -> set[str]:
    """Matches at word starts and skips "iş bankac..." so that "iş bankacılığı" is not İş Bankası."""
    q = fold(query)
    return {bank for bank, aliases in BANK_ALIASES.items()
            if any(re.search(rf"\b{a}", q) and not re.search(rf"\b{a}ac", q) for a in aliases)}


class Searcher:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.chunks = load_chunks()
        self.bm25 = BM25Okapi([tokenize(c["context"] + " " + c["text"]) for c in self.chunks])
        self.preset = MODELS[model_name]
        self.vectors, self.model = self._load_dense(model_name)
        self.reranker: Reranker | None = None              # loaded on the first "rerank" search

    def _load_dense(self, model_name: str):
        folder = INDEX_DIR / model_name
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if meta["chunk_ids"] != [c["id"] for c in self.chunks]:
            raise RuntimeError(f"{folder} is out of date: chunks.jsonl has changed, run embed_index.py again")
        return np.load(folder / "embeddings.npy"), load_model(self.preset)

    def _allowed(self, banks: set[str], include_privacy: bool) -> np.ndarray:
        """Mask that is True for the chunks that pass the filters."""
        return np.array([(not banks or c["bank"] in banks)
                         and (include_privacy or not c["is_privacy_notice"])
                         for c in self.chunks])

    @staticmethod
    def _top(scores: np.ndarray, mask: np.ndarray, k: int) -> list[int]:
        scores = np.where(mask, scores, -np.inf)
        order = np.argsort(-scores)[:k]
        return [int(i) for i in order if np.isfinite(scores[i])]

    def bm25_ranking(self, query: str, mask: np.ndarray, k: int) -> list[int]:
        return self._top(self.bm25.get_scores(tokenize(query)), mask, k)

    def dense_ranking(self, query: str, mask: np.ndarray, k: int) -> list[int]:
        q = self.model.encode(self.preset.query_prefix + query, normalize_embeddings=True)
        return self._top(self.vectors @ q, mask, k)

    def search(self, query: str, k: int = 5, mode: str = DEFAULT_MODE, bank: str | None = None,
               include_privacy: bool = False) -> list[Hit]:
        """mode: "bm25", "dense", "hybrid" or "rerank" (hybrid + reranker)."""
        banks = {bank} if bank else detect_banks(query)
        mask = self._allowed(banks, include_privacy)

        bm25 = self.bm25_ranking(query, mask, CANDIDATES) if mode != "dense" else []
        dense = self.dense_ranking(query, mask, CANDIDATES) if mode != "bm25" else []

        fused: dict[int, Hit] = {}
        for ranking, field in [(bm25, "bm25_rank"), (dense, "dense_rank")]:
            for rank, idx in enumerate(ranking, 1):
                hit = fused.setdefault(idx, Hit(self.chunks[idx], 0.0))
                hit.score += 1 / (RRF_K + rank)
                setattr(hit, field, rank)
        hits = dedupe(sorted(fused.values(), key=lambda h: -h.score))
        if mode == "rerank":
            self.reranker = self.reranker or Reranker()
            hits = self.reranker.rerank(query, hits[:max(k, RERANK_CANDIDATES)])
        return hits[:k]


def dedupe(hits: list[Hit]) -> list[Hit]:
    """Keeps only the best hit among those with the same text.

    Banks repeat text across documents: Akbank's credit card PDF, for example, contains the whole
    retail banking agreement. Both copies stay in the index, since either is a valid source, but
    they should not take up two of the top 5 places.
    """
    seen, out = set(), []
    for h in hits:
        key = fold(h.chunk["text"].split("\n", 1)[-1])[:500]   # the heading line may differ
        if key not in seen:
            seen.add(key)
            out.append(h)
    return out


# --------------------------------------------------------------------------- #
def print_hits(hits: list[Hit]) -> None:
    for n, h in enumerate(hits, 1):
        c = h.chunk
        pages = f"p.{c['page_start']}" if c["page_start"] else "HTML"
        flags = " [SAMPLE VALUE]" if c["is_example"] else ""
        print(f"\n{n}. {c['id']}  ({pages}){flags}  score={h.score:.4f} "
              f"bm25#{h.bm25_rank or '-'} dense#{h.dense_rank or '-'}")
        print(f"   {c['context']}")
        print("   " + c["text"][:300].replace("\n", " ") + ("…" if len(c["text"]) > 300 else ""))


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid search over the bank documents.")
    parser.add_argument("query")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--mode", choices=MODES, default=DEFAULT_MODE)
    parser.add_argument("--bank", choices=sorted(BANK_ALIASES))
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS))
    parser.add_argument("--include-privacy", action="store_true", help="also search personal data notices")
    args = parser.parse_args()

    searcher = Searcher(args.model)
    banks = {args.bank} if args.bank else detect_banks(args.query)
    print(f"Query: {args.query!r} | mode: {args.mode} | bank filter: {', '.join(sorted(banks)) or 'none'}")
    print_hits(searcher.search(args.query, args.k, args.mode, args.bank, args.include_privacy))


if __name__ == "__main__":
    main()
