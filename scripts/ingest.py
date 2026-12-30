"""Turns the collected documents into searchable chunks.

Usage:
    python scripts/ingest.py

Input : data/sources.csv + data/raw/  (+ data/manual/ocr_fixes.json)
Output: data/processed/chunks.jsonl  (one chunk per line)

Chunk types:
  - fee_table : rows of one fee table, with its heading path
  - pdf_text  : contract or form text, split at section boundaries

Every chunk has a 'context' field (bank | document | section). It is indexed together with
the text, so a chunk that starts with "Madde 7" (Article 7) still says which bank's which
contract it comes from.
"""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from fee_tables import FeeTable, parse_fee_page, row_to_text
from pdf_chunks import TARGET_CHARS, chunk_pdf

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
SOURCES_CSV = ROOT / "data" / "sources.csv"
OCR_FIXES = ROOT / "data" / "manual" / "ocr_fixes.json"
OUT_FILE = ROOT / "data" / "processed" / "chunks.jsonl"

BANK_NAMES = {"akbank": "Akbank", "garanti": "Garanti BBVA", "isbank": "İş Bankası",
              "yapikredi": "Yapı Kredi"}
DOC_NAMES = {
    "ucret_tarifesi": "Ürün ve hizmet ücretleri",
    "bireysel_musteri_sozlesmesi": "Bireysel müşteri / bankacılık hizmetleri sözleşmesi",
    "kredi_karti_sozlesmesi": "Kredi kartı sözleşmesi",
    "tuketici_kredisi_sozlesmesi": "Tüketici kredisi sözleşmesi",
    "tuketici_kredisi_bilgi_formu": "Tüketici kredisi sözleşme öncesi bilgi formu",
    "diger": "Bilgi formu",
}
OCR_SUFFIX = "_ocr"

# Consumer loan forms and contract annexes are filled in for a sample loan (e.g. 20,000 TL,
# 10 instalments). They are flagged so that the assistant does not present them as real rates.
# The same section in credit card contracts holds REAL card fees, so the section rule applies
# only to consumer loan contracts, and only when an amount is filled in.
EXAMPLE_DOC_TYPES = {"tuketici_kredisi_bilgi_formu"}
EXAMPLE_PLAN = re.compile(r"ÖRNEK ÖDEME PLANI|Örnek Kredi Bilgileri|Örnek ödeme planı", re.IGNORECASE)
LOAN_TABLE = re.compile(r"Krediye İlişkin Bilgiler", re.IGNORECASE)
FILLED_AMOUNT = re.compile(r"\d{1,3}(\.\d{3})*,\d{2} TL")


def is_example(doc_type: str, section: str, text: str) -> bool:
    if doc_type in EXAMPLE_DOC_TYPES or EXAMPLE_PLAN.search(text) or EXAMPLE_PLAN.search(section):
        return True
    return (doc_type == "tuketici_kredisi_sozlesmesi" and bool(LOAN_TABLE.search(section))
            and bool(FILLED_AMOUNT.search(text)))


# --------------------------------------------------------------------------- #
# Sources
# --------------------------------------------------------------------------- #
def load_sources() -> list[dict]:
    """Reads sources.csv, replacing scanned PDFs with their OCR copies.

    An OCR copy has no URL of its own and inherits the one of the original.
    """
    with SOURCES_CSV.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    by_key = {(r["bank"], r["file"]): r for r in rows}
    selected = []
    for r in rows:
        stem, ext = r["file"].rsplit(".", 1)
        if (r["bank"], f"{stem}{OCR_SUFFIX}.{ext}") in by_key:
            continue                                  # scanned original: its copy is used instead
        if stem.endswith(OCR_SUFFIX):
            original = by_key.get((r["bank"], f"{stem[:-len(OCR_SUFFIX)]}.{ext}"))
            r = {**r, "url": original["url"] if original else r["url"], "ocr": True}
        selected.append(r)
    return selected


def make_chunk(src: dict, n: int, chunk_type: str, section: str, text: str,
               page_start: int | None = None, page_end: int | None = None, **extra) -> dict:
    bank, doc_type = src["bank"], src["doc_type"]
    doc_name = DOC_NAMES.get(doc_type, doc_type)
    return {
        "id": f"{bank}/{Path(src['file']).stem}#{n:04d}",
        "bank": bank,
        "doc_type": doc_type,
        "chunk_type": chunk_type,
        "source_file": f"{bank}/{src['file']}",
        "url": src["url"],
        "page_start": page_start,
        "page_end": page_end,
        "section": section,
        "context": " | ".join(x for x in [BANK_NAMES[bank], doc_name, section] if x),
        "text": text,
        "char_count": len(text),
        "is_example": is_example(doc_type, section, text),
        "is_privacy_notice": extra.get("is_privacy_notice", False),
        "ocr": bool(src.get("ocr")),
    }


# --------------------------------------------------------------------------- #
# Fee tables
# --------------------------------------------------------------------------- #
def split_table(table: FeeTable) -> list[list[str]]:
    """Splits the rows of a long table into groups of similar size.

    Filling each chunk up to the limit left single-row leftovers. In Garanti's EFT table the
    most expensive row ended up alone in a chunk and ranked first for "how much is an EFT?".
    """
    lines = [row_to_text(row) for row in table.rows]
    total = sum(len(line) for line in lines)
    n_groups = max(1, math.ceil(total / TARGET_CHARS))
    per_group = total / n_groups
    # A row goes to the group that contains its midpoint, which keeps the groups balanced
    groups: list[list[str]] = [[] for _ in range(n_groups)]
    position = 0
    for line in lines:
        index = min(n_groups - 1, int((position + len(line) / 2) / per_group))
        groups[index].append(line)
        position += len(line)
    return [g for g in groups if g]


def fee_chunks(src: dict) -> list[dict]:
    html = (RAW_DIR / src["bank"] / src["file"]).read_text(encoding="utf-8", errors="replace")
    chunks = []
    for table in parse_fee_page(html):
        section = " > ".join(table.path)
        for lines in split_table(table):
            text = f"{section}\n" + "\n".join(lines) if section else "\n".join(lines)
            chunks.append(make_chunk(src, len(chunks), "fee_table", section, text))
    return chunks


# --------------------------------------------------------------------------- #
# PDFs
# --------------------------------------------------------------------------- #
def pdf_chunks(src: dict, fixes: dict) -> list[dict]:
    key = f"{src['bank']}/{src['file']}"
    chunks = []
    for c in chunk_pdf(RAW_DIR / key, fixes.get(key)):
        chunks.append(make_chunk(src, len(chunks), "pdf_text", c.section, c.text,
                                 c.page_start, c.page_end, is_privacy_notice=c.is_privacy_notice))
    return chunks


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def print_stats(chunks: list[dict]) -> None:
    print("\n| bank | fee_table | pdf_text | total | chars |")
    print("|---|---|---|---|---|")
    by_bank = defaultdict(Counter)
    chars = Counter()
    for c in chunks:
        by_bank[c["bank"]][c["chunk_type"]] += 1
        chars[c["bank"]] += c["char_count"]
    for bank in sorted(by_bank):
        t = by_bank[bank]
        print(f"| {bank} | {t['fee_table']} | {t['pdf_text']} | {sum(t.values())} | {chars[bank]:,} |")

    print("\n| type | chunks | min | median | p90 | max |")
    print("|---|---|---|---|---|---|")
    for kind in ["fee_table", "pdf_text"]:
        lens = sorted(c["char_count"] for c in chunks if c["chunk_type"] == kind)
        p90 = lens[int(len(lens) * 0.9)]
        print(f"| {kind} | {len(lens)} | {lens[0]} | {int(statistics.median(lens))} | {p90} | {lens[-1]} |")

    flags = {k: sum(c[k] for c in chunks) for k in ["is_example", "is_privacy_notice", "ocr"]}
    print(f"\nFlagged chunks: sample values {flags['is_example']}, privacy notices "
          f"{flags['is_privacy_notice']}, OCR {flags['ocr']}")


def main() -> None:
    fixes = json.loads(OCR_FIXES.read_text(encoding="utf-8")) if OCR_FIXES.exists() else {}
    fixes = {k: v for k, v in fixes.items() if not k.startswith("_")}
    chunks: list[dict] = []
    for src in load_sources():
        new = fee_chunks(src) if src["file"].endswith(".html") else pdf_chunks(src, fixes)
        print(f"  {src['bank']}/{src['file']:42} → {len(new):4} chunks")
        chunks += new

    ids = [c["id"] for c in chunks]
    assert len(ids) == len(set(ids)), "chunk ids must be unique"

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"\n{len(chunks)} chunks written to {OUT_FILE.relative_to(ROOT)}")
    print_stats(chunks)


if __name__ == "__main__":
    main()
