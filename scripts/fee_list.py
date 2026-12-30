"""Returns a bank's fee rows in full, without an LLM.

RAG answers list questions such as "all card fees" badly. The model sees 5 chunks, while
Garanti's card fees are 124 rows spread over 15 chunks, so the list looks complete but is not.
The data is already tabular, so it is shown directly.

Dictionary keys are Turkish because they are also the column names on the screen.
"""

from __future__ import annotations

import re
from pathlib import Path

from fee_tables import amount_range, parse_fee_page
from text_norm import fold

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
LIST_QUESTION = re.compile(r"\b(butun|tum|hepsi|hepsini|listele\w*|listesi|ucretleri|ucretler|aidatlari)\b")
ENDING = re.compile(r"(leri|lari|ler|lar|i|u)$")


def load_fee_rows(bank: str) -> list[dict]:
    """Every row of the bank's fee page, in page order."""
    html = (RAW_DIR / bank / "ucret_tarifesi.html").read_text(encoding="utf-8")
    return [{"kategori": table.path[0] if table.path else "Diğer",
             "bölüm": " > ".join(table.path[1:]),
             "masraf": row["masraf"],
             "tutar": amount_range(row["asgari_tutar"], row["azami_tutar"])
                      or ("" if row["asgari_oran"] or row["azami_oran"] else "belirtilmemiş"),
             "oran": amount_range(row["asgari_oran"], row["azami_oran"]),
             "açıklama": row["aciklama"],
             "güncelleme": row["guncelleme"]}
            for table in parse_fee_page(html) for row in table.rows]


def filter_rows(rows: list[dict], category: str = "", text: str = "") -> list[dict]:
    """Rows that contain every search word, ignoring case, Turkish letters and plural endings."""
    words = search_words(text)
    return [r for r in rows if (not category or r["kategori"] == category)
            and count_matches(r, words) == len(words)]


def closest_rows(rows: list[dict], category: str, text: str) -> list[dict]:
    """Fallback: the rows matching the most search words, and at least half of them."""
    words = search_words(text)
    scored = [(count_matches(r, words), r) for r in rows if not category or r["kategori"] == category]
    best = max((n for n, _ in scored), default=0)
    return [r for n, r in scored if n == best] if best and best * 2 >= len(words) else []


def search_words(text: str) -> list[str]:
    """"kartları" -> "kart", "ücretleri" -> "ucret"; short words are left alone."""
    # Garanti and Akbank list card fees under "kart" (card), not "kredi kartı" (credit card)
    text = fold(text).replace("kredi kart", "kart")
    return [ENDING.sub("", w) if len(w) > 4 else w for w in text.split()]


def count_matches(row: dict, words: list[str]) -> int:
    content = fold(" ".join(row.values()))
    return sum(w in content for w in words)


def is_list_question(question: str) -> bool:
    return bool(LIST_QUESTION.search(fold(question)))


# --------------------------------------------------------------------------- #
# Simplification for display (merges repetition, drops no information)
# --------------------------------------------------------------------------- #
EXTRA_CARD = re.compile(r"\bek kart\b")
CARD_WORDS = re.compile(r"\s*-?\s*\b((ek|asil) )?kart\b")      # "Gold Ek Kart Ücreti" ≈ "Gold Kart Ücreti"
TAX = re.compile(r"bsmv\W*(dahil|haric)")
LEADING_TAX = re.compile(r"^\(?BSMV\s+\w+\)?\.\s+", re.IGNORECASE)     # "BSMV dâhil. Ürün ..."
ONLY_TAX = re.compile(r"\W*bsmv\W*(dahil|haric)(dir|tir)?\W*")


def group_rows(rows: list[dict]) -> dict[str, list[dict]]:
    """Groups rows by their section on the page, e.g. Bonus or Miles&Smiles."""
    several = len({r["kategori"] for r in rows}) > 1     # a search can span several categories
    groups: dict[str, list[dict]] = {}
    for r in rows:
        title = r["bölüm"] or "Genel"
        groups.setdefault(f"{r['kategori']} > {title}" if several else title, []).append(r)
    return groups


def fee_text(row: dict) -> str:
    rate = "" if row["tutar"] and re.fullmatch(r"%0(,0+)?", row["oran"]) else row["oran"]
    return " · ".join(v for v in (row["tutar"], rate) if v)


def simplify(rows: list[dict]) -> list[dict]:
    """Moves supplementary card fees into the main card's row and the tax (BSMV) into its own column."""
    out, main_rows = [], {}
    for r in rows:
        name, note = fold(r["masraf"]), fold(r["açıklama"])
        tax = set(TAX.findall(note))
        tax_text = {"dahil": "dahil", "haric": "hariç"}[tax.pop()] if len(tax) == 1 else ""
        detail = LEADING_TAX.sub("", r["açıklama"]) if tax_text else r["açıklama"]
        shown = {"Masraf": r["masraf"], "Ücret": fee_text(r), "Ek kart": "", "BSMV": tax_text,
                 "Not": "" if ONLY_TAX.fullmatch(note) else detail,
                 "Güncelleme": r["güncelleme"]}
        out.append((shown, bool(EXTRA_CARD.search(name))))
        if not out[-1][1]:
            main_rows.setdefault(_card_key(shown), []).append(shown)

    result = []
    for shown, is_extra in out:
        # Merge only if exactly one main card has the same note, tax and date
        mains = main_rows.get(_card_key(shown), [])
        if is_extra and len(mains) == 1 and not mains[0]["Ek kart"]:
            mains[0]["Ek kart"] = shown["Ücret"]
        else:
            result.append(shown)
    return result


def _card_key(shown: dict) -> tuple:
    name = CARD_WORDS.sub("", fold(shown["Masraf"]))
    return (" ".join(name.split()), shown["BSMV"], fold(shown["Not"]), shown["Güncelleme"])


def drop_repeats(rows: list[dict]) -> tuple[list[dict], str]:
    """Drops empty columns, and returns the date separately if all rows share it."""
    dates = {r["Güncelleme"] for r in rows}
    date = dates.pop() if len(dates) == 1 else ""
    columns = [c for c in rows[0] if any(r[c] for r in rows) and not (c == "Güncelleme" and date)]
    return [{c: r[c] for c in columns} for r in rows], date
