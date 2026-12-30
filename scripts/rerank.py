"""Reranks search candidates with a cross-encoder.

The embedding model encodes the question and each chunk separately. That is fast enough for
every chunk, but the two are never compared directly. A cross-encoder reads them together,
which is more accurate but slow, so it only sees the top 20 candidates.

Model download (2.3 GB, once):
    .venv/bin/hf download BAAI/bge-reranker-v2-m3 --include "*.json" --include "*.safetensors" --include "*.model"
"""

from __future__ import annotations

RERANK_MODEL = "BAAI/bge-reranker-v2-m3"   # multilingual, Apache 2.0
RERANK_CANDIDATES = 20                      # the answer is in the top 20 for 29 of the 30 test questions
MAX_TOKENS = 1024                           # question + chunk; fits the longest chunks


class Reranker:
    def __init__(self, model_name: str = RERANK_MODEL):
        from sentence_transformers import CrossEncoder     # slow import

        self.model = CrossEncoder(model_name, max_length=MAX_TOKENS)

    def rerank(self, query: str, hits: list) -> list:
        """Sorts the hits by relevance to the question; hit.score becomes the new score."""
        if not hits:
            return []
        # The context says which product a fee row belongs to
        pairs = [(query, h.chunk["context"] + "\n" + h.chunk["text"]) for h in hits]
        for hit, score in zip(hits, self.model.predict(pairs, batch_size=4)):
            hit.score = float(score)
        return sorted(hits, key=lambda h: -h.score)
