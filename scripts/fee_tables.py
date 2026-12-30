"""Parses the banks' fee schedule pages into one common table structure.

All four banks follow the same template, set by the banking regulator (BDDK):
    fee | min amount | min rate | max amount | max rate | description | last update
Only the HTML differs. Akbank, Garanti and Yapı Kredi use <table> inside accordions, while
İşbank uses <div class="UHU_...">. There is one parser per layout, and both return FeeTable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from bs4 import BeautifulSoup, Tag

FIELDS = ["masraf", "asgari_tutar", "asgari_oran", "azami_tutar", "azami_oran", "aciklama", "guncelleme"]

# The page title is the same for every table, so it is left out of the heading path
PAGE_TITLES = {"ürün ve hizmet ücretleri"}


@dataclass
class FeeTable:
    """A fee table: heading path, e.g. ['Para Transferi', 'Havale Ücreti'], and rows."""
    path: list[str]
    rows: list[dict] = field(default_factory=list)   # dicts keyed by FIELDS


# --------------------------------------------------------------------------- #
# Cell cleaning
# --------------------------------------------------------------------------- #
def clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()
    return "" if text in {"-", "–", "—"} else text


def normalize_amount(value: str) -> str:
    """Converts Garanti's '797.68 TL' and '1.14 %' to the Turkish format ('797,68 TL', '%1,14').

    The other banks already use the Turkish format.
    """
    m = re.fullmatch(r"(\d+)\.(\d{1,2}) ?TL", value)
    if m:
        whole = f"{int(m.group(1)):,}".replace(",", ".")
        return f"{whole},{m.group(2)} TL"
    m = re.fullmatch(r"(\d+)(?:\.(\d+))? ?%", value)
    if m:
        return f"%{m.group(1)}" + (f",{m.group(2)}" if m.group(2) else "")
    m = re.fullmatch(r"(\d+(?:,\d+)?) ?TL", value)          # '19,94TL' -> '19,94 TL'
    if m:
        return f"{m.group(1)} TL"
    return value


def row_from_cells(cells: list[str]) -> dict | None:
    """Maps the 7 cells of a row to FIELDS; None for header and empty rows."""
    if len(cells) < 6 or not cells[0]:
        return None
    cells = (cells + [""] * 7)[:7]
    row = dict(zip(FIELDS, cells))
    for key in ["asgari_tutar", "asgari_oran", "azami_tutar", "azami_oran"]:
        row[key] = normalize_amount(row[key])
        if key.endswith("oran") and re.fullmatch(r"\d+(,\d+)?", row[key]):
            row[key] = "%" + row[key]                         # Yapı Kredi writes rates without the % sign
    return row


# --------------------------------------------------------------------------- #
# <table> layout (Akbank, Garanti, Yapı Kredi)
# --------------------------------------------------------------------------- #
HEADER_CLASS = re.compile(r"head|title|button|trigger|toggle", re.IGNORECASE)


def section_title(node: Tag, ancestors: set[int]) -> str | None:
    """Title of an accordion or section: its first direct child that looks like a heading.

    The child that contains the table (listed in ancestors) does not count.
    """
    for child in node.find_all(recursive=False):
        if id(child) in ancestors:
            continue
        is_header = (child.name in {"h1", "h2", "h3", "h4", "h5", "button"}
                     or HEADER_CLASS.search(" ".join(child.get("class") or [])))
        if is_header:
            text = clean(child.get_text(" "))
            if text and len(text) < 120:
                return text
    return None


def heading_path(table: Tag) -> list[str]:
    """Headings above the table, outermost first."""
    parents = list(table.parents)
    ancestors = {id(table)} | {id(p) for p in parents}
    titles = [t for p in parents if (t := section_title(p, ancestors))]
    path = []
    for title in reversed(titles):
        if title.lower() not in PAGE_TITLES and (not path or path[-1] != title):
            path.append(title)
    return path


def parse_table_layout(soup: BeautifulSoup) -> list[FeeTable]:
    tables = []
    for table in soup.find_all("table"):
        trs = table.find_all("tr")
        if not trs:
            continue
        header = [clean(c.get_text(" ")) for c in trs[0].find_all(["th", "td"])]
        path = heading_path(table)
        # A first column header other than 'Masraf' (fee), e.g. 'FAST Gönderim', is informative
        if header and header[0] and header[0].lower() != "masraf" and header[0] not in path:
            path.append(header[0])
        rows = [row_from_cells([clean(c.get_text(" ")) for c in tr.find_all(["td", "th"])])
                for tr in trs[1:]]
        rows = [r for r in rows if r]
        if rows:
            tables.append(FeeTable(path, rows))
    return tables


# --------------------------------------------------------------------------- #
# <div class="UHU_..."> layout (İşbank)
# --------------------------------------------------------------------------- #
def _meta(row: Tag, cls: str) -> str:
    cell = row.find("div", class_=cls)
    span = cell.find("span") if cell else None
    return clean(span.get_text(" ")) if span else ""


def parse_isbank_layout(soup: BeautifulSoup) -> list[FeeTable]:
    """Group heading > product heading > subheading > rows."""
    tables = []
    for sub in soup.find_all("div", class_="UHU_itemSub"):
        item = sub.find_parent("div", class_="UHU_item")
        group = sub.find_previous("div", class_="UHU_group_header")
        item_header = item.find("div", class_="UHU_item_header") if item else None
        sub_header = sub.find("div", class_="UHU_itemSub_header")
        path = [clean(x.get_text(" ")) for x in (group, item_header, sub_header) if x]
        rows = []
        for r in sub.find_all("div", class_="UHU_item_icerikC"):
            desc = r.find("div", class_="UHU_item_icerikF")
            cells = [clean(r.find("div", class_="UHU_item_icerikH").get_text(" ")),
                     _meta(r, "UHU_item_icerik1"), _meta(r, "UHU_item_icerik2"),
                     _meta(r, "UHU_item_icerik3"), _meta(r, "UHU_item_icerik4"),
                     clean(desc.get_text(" ")) if desc else "", _meta(r, "UHU_item_icerik5")]
            if (row := row_from_cells(cells)):
                rows.append(row)
        if rows:
            tables.append(FeeTable(path, rows))
    return tables


def merge_same_section(tables: list[FeeTable]) -> list[FeeTable]:
    """Merges consecutive tables that share a heading path.

    Akbank puts every fee in its own <table>. Left separate, dozens of nearly identical
    one-row chunks compete with each other in search.
    """
    merged: list[FeeTable] = []
    for table in tables:
        if merged and merged[-1].path == table.path:
            merged[-1].rows.extend(table.rows)
        else:
            merged.append(table)
    return merged


def parse_fee_page(html: str) -> list[FeeTable]:
    soup = BeautifulSoup(html, "html.parser")
    is_isbank = soup.find("div", class_="UHU_item_icerikC") is not None
    return merge_same_section(parse_isbank_layout(soup) if is_isbank else parse_table_layout(soup))


# --------------------------------------------------------------------------- #
# Conversion to text
# --------------------------------------------------------------------------- #
def amount_range(low: str, high: str) -> str:
    if low and high and low != high:
        return f"{low} – {high}"
    return high or low


def row_to_text(row: dict) -> str:
    """Turns a row into one readable line, skipping empty fields."""
    parts = []
    amount = amount_range(row["asgari_tutar"], row["azami_tutar"])
    rate = amount_range(row["asgari_oran"], row["azami_oran"])
    if amount:
        parts.append(f"tutar {amount}")
    if rate:
        parts.append(f"oran {rate}")
    text = f"- {row['masraf']}: " + (", ".join(parts) if parts else "tutar belirtilmemiş")
    if row["aciklama"]:
        text += f". {row['aciklama'].rstrip('.')}"
    if row["guncelleme"]:
        text += f" (güncelleme: {row['guncelleme']})"
    return text
