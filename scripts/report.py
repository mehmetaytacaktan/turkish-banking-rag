"""Checks the collected data set and prints a Markdown report.

Usage:
    python scripts/report.py

Covers which documents each bank has, file sizes and page counts, scanned PDFs that need
OCR, tables in the fee pages, and whether the banks are represented evenly.
"""

from __future__ import annotations

import csv
import logging
from collections import defaultdict
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
SOURCES_CSV = ROOT / "data" / "sources.csv"

REQUIRED_TYPES = ["ucret_tarifesi", "bireysel_musteri_sozlesmesi", "kredi_karti_sozlesmesi",
                  "tuketici_kredisi_sozlesmesi", "tuketici_kredisi_bilgi_formu"]
MIN_FIRST_PAGE_CHARS = 100   # less text than this on page 1 means a cover page or a scan
MIN_CHARS_PER_PAGE = 200     # a lower average means the PDF is scanned
OCR_SUFFIX = "_ocr.pdf"      # manually OCR'd copy of a scanned PDF: <name>_ocr.pdf
IMBALANCE_RATIO = 0.25      # warn when a bank is more than 25% off the average

logging.getLogger("pypdf").setLevel(logging.ERROR)   # hide broken-font warnings


def load_rows() -> list[dict]:
    with SOURCES_CSV.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def pdf_stats(path: Path) -> dict:
    """Page count, and character counts of the first page and the whole text."""
    reader = PdfReader(path)
    first = reader.pages[0].extract_text() or ""
    total = sum(len(p.extract_text() or "") for p in reader.pages)
    return {"pages": len(reader.pages), "first_chars": len(first.strip()), "total_chars": total}


def html_stats(path: Path) -> dict:
    html = path.read_text(encoding="utf-8", errors="replace")
    return {"tables": html.count("<table"), "tl": html.count(" TL")}


def print_matrix(rows: list[dict], banks: list[str]) -> None:
    present = defaultdict(int)
    for r in rows:
        present[(r["bank"], r["doc_type"])] += 1
    print("\n## 1. Documents per bank\n")
    print("| doc_type | " + " | ".join(banks) + " |")
    print("|---|" + "---|" * len(banks))
    for doc_type in REQUIRED_TYPES + ["diger"]:
        cells = []
        for bank in banks:
            n = present[(bank, doc_type)]
            if doc_type == "diger":
                cells.append(f"✅ {n}" if n else "– (optional)")
            else:
                cells.append("✅" if n else "❌ not found")
        print(f"| {doc_type} | " + " | ".join(cells) + " |")


def print_files(rows: list[dict]) -> dict[str, dict]:
    """Prints the file table and returns the PDF statistics."""
    print("\n## 2. Files, pages and extractable text\n")
    print("| bank | file | size (KB) | pages | chars on page 1 | total chars | status |")
    print("|---|---|---|---|---|---|---|")
    stats = {}
    for r in sorted(rows, key=lambda r: (r["bank"], r["file"])):
        path = RAW_DIR / r["bank"] / r["file"]
        size_kb = path.stat().st_size / 1024
        if path.suffix == ".pdf":
            s = pdf_stats(path)
            stats[f"{r['bank']}/{r['file']}"] = s
            # Page 1 may just be a cover, so the average per page decides
            if s["total_chars"] / s["pages"] < MIN_CHARS_PER_PAGE:
                has_copy = (path.with_name(path.stem + OCR_SUFFIX)).exists()
                status = "scanned, OCR copy available" if has_copy else "⚠️ may need OCR"
            elif r["file"].endswith(OCR_SUFFIX):
                status = "OCR copy (manual)"
            elif s["first_chars"] < MIN_FIRST_PAGE_CHARS:
                status = "has text (page 1 is a cover)"
            else:
                status = "has text"
            print(f"| {r['bank']} | {r['file']} | {size_kb:,.0f} | {s['pages']} | "
                  f"{s['first_chars']:,} | {s['total_chars']:,} | {status} |")
        else:
            print(f"| {r['bank']} | {r['file']} | {size_kb:,.0f} | – | – | – | HTML |")
    return stats


def print_html(rows: list[dict]) -> None:
    print("\n## 3. Fee schedule pages\n")
    print("| bank | <table> count | ' TL' count | note |")
    print("|---|---|---|---|")
    for r in sorted(rows, key=lambda r: r["bank"]):
        if r["doc_type"] != "ucret_tarifesi":
            continue
        s = html_stats(RAW_DIR / r["bank"] / r["file"])
        note = "no tables: the data may be in divs" if s["tables"] == 0 else ""
        print(f"| {r['bank']} | {s['tables']} | {s['tl']} | {note} |")


def print_balance(rows: list[dict], banks: list[str], stats: dict[str, dict]) -> None:
    print("\n## 4. Balance\n")
    # Count each document once: an OCR copy replaces its scanned original
    effective = [r for r in rows if not (RAW_DIR / r["bank"] /
                 (Path(r["file"]).stem + OCR_SUFFIX)).exists()]
    counts = {b: sum(r["bank"] == b for r in effective) for b in banks}
    chars = {b: sum(stats[f"{r['bank']}/{r['file']}"]["total_chars"]
                    for r in effective if r["bank"] == b and r["file"].endswith(".pdf"))
             for b in banks}
    print("| bank | documents | PDF text (chars) |")
    print("|---|---|---|")
    for b in banks:
        print(f"| {b} | {counts[b]} | {chars[b]:,} |")
    for label, values in [("document count", counts), ("PDF text volume", chars)]:
        mean = sum(values.values()) / len(values)
        for b, v in values.items():
            if abs(v - mean) > IMBALANCE_RATIO * mean:
                direction = "above" if v > mean else "below"
                print(f"- ⚠️ {b}: {label} is well {direction} the average "
                      f"({v:,} vs {mean:,.0f})")


def main() -> None:
    rows = load_rows()
    banks = sorted({r["bank"] for r in rows})
    print_matrix(rows, banks)
    stats = print_files(rows)
    print_html(rows)
    print_balance(rows, banks, stats)


if __name__ == "__main__":
    main()
