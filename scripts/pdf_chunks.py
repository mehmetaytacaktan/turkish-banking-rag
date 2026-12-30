"""Extracts clean text from PDFs and splits it into chunks that respect section boundaries.

Steps:
  1. extract_pages    : text per page with PyMuPDF (pypdf duplicates text in some of the PDFs)
  2. drop_boilerplate : removes repeated headers and footers, and page numbers
  3. to_blocks        : joins lines into paragraphs and marks headings
  4. chunk_blocks     : builds sections from the headings and splits them by size

Chunks do not overlap; each one carries its section title instead.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf

TARGET_CHARS = 1200   # target chunk length
MAX_CHARS = 1800      # longer paragraphs are split into sentences
MIN_SECTION_CHARS = 250   # shorter sections are merged with the next one


@dataclass
class Block:
    """A paragraph or heading, with the page it starts on."""
    text: str
    page: int
    is_heading: bool = False


@dataclass
class PdfChunk:
    text: str
    section: str
    page_start: int
    page_end: int

    @property
    def is_privacy_notice(self) -> bool:
        """Personal data (KVKK) notices never answer fee questions; search skips them by default."""
        return bool(PRIVACY.search(self.section))


PRIVACY = re.compile(r"KİŞİSEL VERİ|AYDINLATMA METNİ|AÇIK RIZA|KVKK|Kişisel Veri", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# 1-2. Extraction and clean-up
# --------------------------------------------------------------------------- #
def extract_pages(path: Path) -> list[str]:
    with pymupdf.open(path) as doc:
        return [page.get_text() for page in doc]


def _line_key(line: str) -> str:
    """Ignores digits and spaces, so 'Sayfa 3/20' and 'Sayfa 4/20' (page 3/20) count as repeats."""
    return re.sub(r"[\d\s]+", "", line).lower()


# Garbage characters from symbol fonts, such as bullets
JUNK_CHARS = re.compile(r"[\ufffd\ue000-\uf8ff\u200b\u00ad]")
ALWAYS_DROP = re.compile(r"^(ÖRNEKTİR|MÜŞTERİ NÜSHASI|\d{1,3}|\d{1,3}\s*/\s*\d{1,3}|Sayfa \d+.*)$",
                         re.IGNORECASE)


def drop_boilerplate(pages: list[str]) -> list[list[str]]:
    """Removes page numbers and short lines that appear on at least half of the pages."""
    # A soft hyphen (U+00AD) at the end of a line splits a word. Make it a normal hyphen so
    # that to_blocks can rejoin the word (Yapı Kredi's PDFs use it).
    page_lines = [[JUNK_CHARS.sub("", re.sub("\u00ad\\s*$", "-", l)).strip() for l in p.splitlines()]
                  for p in pages]
    counts = Counter(k for lines in page_lines for k in {_line_key(l) for l in lines if l})
    threshold = max(3, len(pages) * 0.5)
    repeated = {k for k, c in counts.items() if c >= threshold and k}
    cleaned = []
    for lines in page_lines:
        kept = [l for l in lines
                if not (l and (ALWAYS_DROP.match(l) or (_line_key(l) in repeated and len(l) < 250)))]
        cleaned.append(kept)
    return cleaned


# --------------------------------------------------------------------------- #
# 3. Paragraphs and headings
# --------------------------------------------------------------------------- #
UPPER = "A-ZÇĞİÖŞÜ"
HEADING_PATTERNS = [
    re.compile(r"^(MADDE|Madde)\s*\d+\s*[-–.:)]"),                      # MADDE 7- Gecikme ...
    re.compile(rf"^\d{{1,2}}\s*[.)-]\s+[{UPPER}][{UPPER}0-9 ,/()'’&\-]{{3,}}$"),   # 3. TANIMLAR
    re.compile(rf"^[{UPPER}][{UPPER}0-9 ,/()'’&.:\-]{{6,90}}$"),         # ÜRÜN ADI: ÇEK DEFTERİ
]
SENTENCE_END = re.compile(r"[.:;!?]$")

# Numbered subheadings such as '4.2.1. Genel Hükümler'. Ordinary clauses can start the same
# way ('1.1 Banka ile Müşteri ...'), so a title must also be short and mostly capitalised.
SUBNUMBERED = re.compile(r"^\d{1,2}(\.\d{1,2}){1,3}\.?\s+(\S.*)$")
CONNECTORS = {"ve", "ile", "veya", "ya", "da", "de", "için", "ait", "olan", "bu", "na", "ne", "a", "e"}


def _looks_like_title(text: str) -> bool:
    if len(text) > 70 or text.endswith((",", ";")):
        return False
    words = [w for w in re.split(r"[\s’'/]+", text) if w and w.lower() not in CONNECTORS]
    capitalized = sum(w[:1].isupper() or w[:1].isdigit() for w in words)
    return bool(words) and capitalized / len(words) >= 0.7


def is_heading(line: str) -> bool:
    if len(line) > 110 or len(line.split()) < 2 and not line.upper().startswith("MADDE"):
        return False
    if any(p.match(line) for p in HEADING_PATTERNS):
        return True
    m = SUBNUMBERED.match(line)
    return bool(m) and _looks_like_title(m.group(2))


def to_blocks(pages: list[list[str]]) -> list[Block]:
    """Rebuilds paragraphs from the PDF's line breaks.

    An empty line or the end of a sentence closes a paragraph; headings become their own blocks.
    """
    blocks: list[Block] = []
    buf, buf_page = [], 1

    def flush():
        nonlocal buf
        if buf:
            text = re.sub(r"\s+", " ", " ".join(buf)).strip()
            if text:
                blocks.append(Block(text, buf_page))
        buf = []

    for page_no, lines in enumerate(pages, 1):
        for line in lines:
            if not line:
                flush()
                continue
            if is_heading(line):
                flush()
                # Join headings that span several lines
                if blocks and blocks[-1].is_heading and blocks[-1].page == page_no \
                        and not line.upper().startswith("MADDE") and len(blocks[-1].text) < 90:
                    blocks[-1].text += " " + line
                else:
                    blocks.append(Block(line, page_no, is_heading=True))
                continue
            if not buf:
                buf_page = page_no
            # Rejoin hyphenated words: 'sözleş-' + 'me' -> 'sözleşme'
            if buf and buf[-1].endswith("-") and line[:1].islower():
                buf[-1] = buf[-1][:-1] + line
            else:
                buf.append(line)
            if SENTENCE_END.search(line) and len(" ".join(buf)) > 400:
                flush()
    flush()
    return blocks


# --------------------------------------------------------------------------- #
# 4. Sections and chunks
# --------------------------------------------------------------------------- #
def split_long(text: str) -> list[str]:
    """Splits a paragraph longer than MAX_CHARS at sentence boundaries."""
    if len(text) <= MAX_CHARS:
        return [text]
    sentences = re.split(r"(?<=[.;:])\s+(?=[\"“(]?[" + UPPER + r"0-9a-zçğıöşü])", text)
    parts, cur = [], ""
    for s in sentences:
        if cur and len(cur) + len(s) + 1 > TARGET_CHARS:
            parts.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        parts.append(cur)
    # Still too long (table text, very long legal sentences): cut at the last comma that fits,
    # otherwise at a space, so that words stay whole
    out = []
    for p in parts:
        while len(p) > MAX_CHARS:
            window = p[:MAX_CHARS]
            cut = window.rfind(", ", TARGET_CHARS)
            cut = cut + 1 if cut != -1 else window.rfind(" ", TARGET_CHARS)
            cut = cut if cut > 0 else MAX_CHARS
            out.append(p[:cut].strip())
            p = p[cut:].strip()
        out.append(p)
    return out


def build_sections(blocks: list[Block]) -> list[tuple[str, list[Block]]]:
    """Starts a section at every heading and merges very short sections with the next one."""
    sections: list[tuple[str, list[Block]]] = []
    title, body = "", []
    for b in blocks:
        if b.is_heading:
            if body or title:
                sections.append((title, body))
            title, body = b.text, []
        else:
            body.append(b)
    sections.append((title, body))

    merged: list[tuple[str, list[Block]]] = []
    for title, body in sections:
        size = sum(len(b.text) for b in body)
        if merged and sum(len(b.text) for b in merged[-1][1]) < MIN_SECTION_CHARS:
            prev_title, prev_body = merged[-1]
            # Keep the title of the short section; this title becomes a paragraph in the text
            heading_block = [Block(title, body[0].page if body else prev_body[-1].page if prev_body else 1,
                                   is_heading=True)] if title else []
            merged[-1] = (prev_title or title, prev_body + heading_block + body)
        else:
            merged.append((title, body))
    return [(t, b) for t, b in merged if b or t]


def chunk_blocks(blocks: list[Block]) -> list[PdfChunk]:
    chunks: list[PdfChunk] = []
    for title, body in build_sections(blocks):
        pieces = [(part, b.page) for b in body for part in split_long(b.text)]
        # The heading may be part of the sentence ('4.4.16. Talimatlı EFT Ücreti: Kredi kartından ...'),
        # so it is prepended to the first paragraph of the section
        if title and pieces:
            first, page = pieces[0]
            pieces[0] = (f"{title}\n{first}", page)
        section_start = len(chunks)
        cur, pages = [], []
        for text, page in pieces:
            if cur and sum(len(t) for t in cur) + len(text) > TARGET_CHARS:
                chunks.append(PdfChunk("\n".join(cur), title, pages[0], pages[-1]))
                cur, pages = [], []
            cur.append(text)
            pages.append(page)
        if cur:
            tail = "\n".join(cur)
            prev = chunks[-1] if len(chunks) > section_start else None
            # A short leftover joins the previous chunk of the same section if it fits
            if prev and len(tail) < MIN_SECTION_CHARS and len(prev.text) + len(tail) <= MAX_CHARS:
                prev.text += "\n" + tail
                prev.page_end = pages[-1]
            else:
                chunks.append(PdfChunk(tail, title, pages[0], pages[-1]))
    return chunks


def chunk_pdf(path: Path, text_fixes: list[dict] | None = None) -> list[PdfChunk]:
    """Splits a PDF into chunks. text_fixes are manually verified OCR corrections (see apply_fix)."""
    pages = extract_pages(path)
    for fix in text_fixes or []:
        pages[fix["page"] - 1] = apply_fix(pages[fix["page"] - 1], fix, path.name)
    return chunk_blocks(to_blocks(drop_boilerplate(pages)))


def apply_fix(text: str, fix: dict, name: str) -> str:
    """Replaces the exact text in 'find', or everything from 'start' to 'end' inclusive.

    A fix that no longer matches raises an error, so a changed OCR file does not go unnoticed.
    """
    where = f"{name} p.{fix['page']}"
    if "find" in fix:
        if fix["find"] not in text:
            raise ValueError(f"{where}: text to fix not found: {fix['find']!r}")
        return text.replace(fix["find"], fix["replace"], 1)
    i = text.find(fix["start"])
    j = text.find(fix["end"], i)
    if i == -1 or j == -1:
        raise ValueError(f"{where}: range not found: {fix['start']!r} … {fix['end']!r}")
    return text[:i] + fix["replace"] + text[j + len(fix["end"]):]
