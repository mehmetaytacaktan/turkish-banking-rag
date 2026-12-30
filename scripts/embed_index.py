"""Computes the chunk embeddings and saves them to disk.

Usage:
    python scripts/embed_index.py                       # default model
    python scripts/embed_index.py --model bge-m3        # another candidate

Input : data/processed/chunks.jsonl
Output: data/index/<model>/embeddings.npy  (chunks x dimensions, float32, L2-normalised)
        data/index/<model>/meta.json        (model name, chunk ids, settings)

There is no vector database on purpose. 2,409 chunks x 768 dimensions is about 7 MB, so exact
cosine similarity in numpy takes milliseconds and loses no accuracy to approximate search.
With hundreds of thousands of chunks, FAISS or Qdrant could replace it behind search.py.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CHUNKS_FILE = ROOT / "data" / "processed" / "chunks.jsonl"
INDEX_DIR = ROOT / "data" / "index"


@dataclass(frozen=True)
class ModelPreset:
    """Some models expect different prefixes for queries and documents; wrong ones hurt quality."""
    hf_name: str
    query_prefix: str = ""
    doc_prefix: str = ""
    max_seq_length: int = 512


MODELS = {
    # Multilingual E5, trained with the "query: " / "passage: " prefixes
    "e5-base": ModelPreset("intfloat/multilingual-e5-base", "query: ", "passage: "),
    "e5-large": ModelPreset("intfloat/multilingual-e5-large", "query: ", "passage: "),
    # BGE-M3 needs no prefix and supports up to 8192 tokens
    "bge-m3": ModelPreset("BAAI/bge-m3", max_seq_length=1024),
    # Small, fast baseline
    "minilm": ModelPreset("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                          max_seq_length=256),
}
DEFAULT_MODEL = "e5-base"


def load_chunks() -> list[dict]:
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def embedding_text(chunk: dict) -> str:
    """Text to embed: context (bank | document | section) + chunk text.

    The section is left out of the context when the text already starts with it.
    """
    text = chunk["text"]
    context = chunk["context"]
    if chunk["section"] and text.startswith(chunk["section"]):
        context = context.rsplit(" | ", 1)[0]
    return f"{context}\n{text}"


def load_model(preset: ModelPreset):
    from sentence_transformers import SentenceTransformer  # slow import
    model = SentenceTransformer(preset.hf_name)
    model.max_seq_length = preset.max_seq_length
    return model


def build(name: str, batch_size: int = 16) -> Path:
    preset = MODELS[name]
    chunks = load_chunks()
    texts = [preset.doc_prefix + embedding_text(c) for c in chunks]

    print(f"Loading model: {preset.hf_name}")
    model = load_model(preset)
    print(f"Encoding {len(texts)} chunks on {model.device} ...")
    start = time.time()
    vectors = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                           show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
    elapsed = time.time() - start

    out = INDEX_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", vectors)
    meta = {
        "model": name,
        "preset": asdict(preset),
        "built_at": date.today().isoformat(),
        "dim": int(vectors.shape[1]),
        "seconds": round(elapsed, 1),
        "chunk_ids": [c["id"] for c in chunks],
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out.relative_to(ROOT)}  ({vectors.shape[0]}×{vectors.shape[1]}, {elapsed:.0f} s)")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Builds the chunk embedding index.")
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS))
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    build(args.model, args.batch_size)


if __name__ == "__main__":
    main()
