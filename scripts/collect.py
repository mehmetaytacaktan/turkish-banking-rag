"""Collects the bank documents (fee schedule HTML pages and contract PDFs).

Usage:
    python scripts/collect.py                 # all banks
    python scripts/collect.py --bank garanti  # a single bank
    python scripts/collect.py --dry-run       # list the matched links, download nothing
    python scripts/collect.py --dry-run --all-candidates   # also list the runners-up

Input : links.txt  (bank | doc_type | url)
Output: data/raw/<bank>/<doc_type>.{html,pdf}  +  data/sources.csv

Document types are Turkish identifiers used across the project:
    ucret_tarifesi                fee schedule
    bireysel_musteri_sozlesmesi   retail customer agreement
    kredi_karti_sozlesmesi        credit card agreement
    tuketici_kredisi_sozlesmesi   consumer loan agreement
    tuketici_kredisi_bilgi_formu  consumer loan pre-contract information form
    diger                         other
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
LINKS_FILE = ROOT / "links.txt"
RAW_DIR = ROOT / "data" / "raw"
SOURCES_CSV = ROOT / "data" / "sources.csv"
CSV_COLUMNS = ["bank", "file", "doc_type", "url", "link_text", "method",
               "downloaded_at", "size_bytes", "sha256"]

USER_AGENT = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
DELAY_RANGE = (2.0, 3.0)   # seconds between requests to the same host
TIMEOUT = 60

PDF_DOC_TYPES = ["bireysel_musteri_sozlesmesi", "kredi_karti_sozlesmesi",
                 "tuketici_kredisi_sozlesmesi", "tuketici_kredisi_bilgi_formu", "diger"]
ALL_DOC_TYPES = ["ucret_tarifesi"] + PDF_DOC_TYPES
MAX_DIGER = 2

LINKS_TEMPLATE = """# banka | doc_type | url
# doc_type: ucret_tarifesi | bireysel_musteri_sozlesmesi | kredi_karti_sozlesmesi |
#           tuketici_kredisi_sozlesmesi | tuketici_kredisi_bilgi_formu | diger | sozlesme_sayfasi
# yapikredi | ucret_tarifesi | https://www.yapikredi.com.tr/bireysel-bankacilik/hesaplama-araclari/urun-ve-hizmet-ucretleri
# yapikredi | sozlesme_sayfasi | https://...
"""


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #
@dataclass
class LinkEntry:
    bank: str
    doc_type: str
    url: str


@dataclass
class PdfLink:
    url: str
    text: str          # link text, taken from a parent element if the link itself says nothing
    order: int         # position on the page

    @property
    def filename(self) -> str:
        return unquote(Path(urlparse(self.url).path).name)


@dataclass
class Candidate:
    link: PdfLink
    doc_type: str
    penalty: int       # 0 = best match; mortgage, car loan, annex etc. add points
    subgroup: str = "" # for 'diger': the keyword group that matched


UNCERTAIN_PENALTY = 2   # at or above this, ask the user instead of downloading


@dataclass
class Selection:
    """The link chosen for one bank and doc_type, plus the other candidates."""
    bank: str
    doc_type: str
    url: str
    link_text: str
    alternatives: list[Candidate] = field(default_factory=list)
    uncertain: bool = False


# --------------------------------------------------------------------------- #
# Text normalisation and matching
# --------------------------------------------------------------------------- #
TR_MAP = str.maketrans("ıİşŞğĞüÜöÖçÇâÂîÎûÛ", "iissgguuooccaaiiuu")


def normalize(text: str) -> str:
    """Lower-cases, maps Turkish letters to ASCII and turns separators into spaces."""
    text = unquote(text).translate(TR_MAP).lower()
    text = text.replace("​", "")             # zero-width space, used on İşbank's pages
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# Rules out business products, foreign-language versions and privacy notices
EXCLUDE_WORDS = ["ticari", "kobi", "kurumsal", "tacir", "ingilizce", "english",
                 "agreement", "isletme", "esnaf",
                 "kvkk", "aydinlatma", "kisisel"]

KREDI_KARTI = r"kredi kart(i|lari)"
TUKETICI = r"(tuketici kredi|ihtiyac kredi)"


def classify(norm: str) -> tuple[str, str] | None:
    """Maps normalised text to (doc_type, subgroup), or None if nothing matches."""
    has = lambda pattern: re.search(pattern, norm) is not None
    is_form = has(r"bilgi formu|bilgilendirme formu|oncesi")

    if has(r"bireysel musteri sozlesme|bankacilik hizmet(leri)? sozlesme") and not is_form:
        return "bireysel_musteri_sozlesmesi", ""
    if has(KREDI_KARTI) and has(r"sozlesme") and not is_form:
        return "kredi_karti_sozlesmesi", ""
    if has(TUKETICI) and has(r"sozlesme") and not is_form:
        return "tuketici_kredisi_sozlesmesi", ""
    if has(r"kredi") and not has(KREDI_KARTI) and (
            has(r"sozlesme oncesi bilgi( ve talep)? formu")
            or has(TUKETICI + r"\w* bilgilendirme formu")):
        return "tuketici_kredisi_bilgi_formu", ""
    for keyword in ["islem gerceklesme sureleri", "temel bankacilik urun bilgi"]:
        if keyword in norm:
            return "diger", keyword
    if has(KREDI_KARTI) and has(r"bilgilendirme formu|bilgi formu"):
        return "diger", "kredi karti bilgilendirme formu"
    return None


def penalty_for(doc_type: str, norm: str) -> int:
    """Ranks candidates of the same type; a higher score is a worse match."""
    score = 0
    if "tarihleri arasinda gecerli" in norm:
        score += 3   # archived version ("valid between X and Y")
    if re.search(r"\b(ek form|ek formlar|kitapcik|ek \d)\b", norm):
        score += 1   # annex or booklet; the main text is preferred
    if doc_type.endswith("_sozlesmesi") and re.search(r"krediye iliskin bilgiler|odeme plan", norm):
        score += 1   # payment plan annex
    if doc_type.startswith("tuketici_kredisi"):
        if re.search(r"konut|tasit|otomobil|arac|alisveris|egitim|okul|tarim|magazada|rehabilitasyon", norm):
            score += 2   # the general-purpose loan is preferred
        if not re.search(TUKETICI, norm):
            score += 1
    if re.search(r"\b(mesafeli|dijital|mobil|internet|ivr)\b", norm):
        score += 1   # the branch version is preferred
    return score


def match_pdf_links(links: list[PdfLink]) -> dict[str, list[Candidate]]:
    """Groups PDF links by type, each sorted by match quality and then page order."""
    by_type: dict[str, list[Candidate]] = {t: [] for t in PDF_DOC_TYPES}
    for link in links:
        norm = normalize(f"{link.text} {link.filename}")
        if any(word in norm.split() for word in EXCLUDE_WORDS) or "/en/" in link.url.lower():
            continue
        result = classify(norm)
        if result is None:
            continue
        doc_type, subgroup = result
        by_type[doc_type].append(Candidate(link, doc_type, penalty_for(doc_type, norm), subgroup))
    for candidates in by_type.values():
        candidates.sort(key=lambda c: (c.penalty, c.link.order))
    return by_type


def select_candidates(bank: str, by_type: dict[str, list[Candidate]]) -> list[Selection]:
    """Picks the best candidate per type ('diger': up to MAX_DIGER, from different subgroups)."""
    selections = []
    for doc_type, candidates in by_type.items():
        if not candidates:
            continue
        if doc_type == "diger":
            seen_groups = set()
            for cand in candidates:
                if cand.subgroup in seen_groups or len(seen_groups) >= MAX_DIGER:
                    continue
                seen_groups.add(cand.subgroup)
                rest = [c for c in candidates if c.subgroup == cand.subgroup and c is not cand]
                selections.append(Selection(bank, doc_type, cand.link.url, cand.link.text, rest))
        else:
            best, rest = candidates[0], candidates[1:]
            selections.append(Selection(bank, doc_type, best.link.url, best.link.text, rest,
                                        uncertain=best.penalty >= UNCERTAIN_PENALTY))
    return selections


# --------------------------------------------------------------------------- #
# Polite HTTP client (delays, robots.txt, 403/429 handling)
# --------------------------------------------------------------------------- #
class BlockedError(Exception):
    """The site returned 403/429; its documents have to be downloaded by hand."""


class PoliteClient:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT,
                                     "Accept-Language": "tr-TR,tr;q=0.9,en;q=0.8"})
        self.last_request: dict[str, float] = {}     # host -> time of the last request
        self.robots: dict[str, RobotFileParser] = {}

    def _wait(self, host: str) -> None:
        elapsed = time.time() - self.last_request.get(host, 0)
        delay = random.uniform(*DELAY_RANGE)
        if elapsed < delay:
            time.sleep(delay - elapsed)
        self.last_request[host] = time.time()

    def allowed(self, url: str) -> bool:
        """Does robots.txt allow this URL?"""
        parsed = urlparse(url)
        host = parsed.netloc
        if host not in self.robots:
            parser = RobotFileParser()
            robots_url = f"{parsed.scheme}://{host}/robots.txt"
            try:
                self._wait(host)
                resp = self.session.get(robots_url, timeout=TIMEOUT)
                # a missing robots.txt means everything is allowed
                parser.parse(resp.text.splitlines() if resp.status_code == 200 else [])
            except requests.RequestException:
                parser.parse([])
            self.robots[host] = parser
        return self.robots[host].can_fetch(USER_AGENT, url)

    def get(self, url: str) -> requests.Response:
        """GET with a single retry on 403/429, then BlockedError."""
        host = urlparse(url).netloc
        for attempt in range(2):
            self._wait(host)
            resp = self.session.get(url, timeout=TIMEOUT)
            if resp.status_code not in (403, 429):
                resp.raise_for_status()
                return resp
            if attempt == 0:
                time.sleep(10)
        raise BlockedError(f"{resp.status_code} {url}")


# --------------------------------------------------------------------------- #
# links.txt and page parsing
# --------------------------------------------------------------------------- #
def read_links(path: Path) -> list[LinkEntry]:
    entries = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 3:
            print(f"  ! links.txt:{line_no} skipped (expected 3 fields): {line}")
            continue
        bank, doc_type, url = parts
        if doc_type not in ALL_DOC_TYPES + ["sozlesme_sayfasi"]:
            print(f"  ! links.txt:{line_no} unknown doc_type: {doc_type}")
            continue
        entries.append(LinkEntry(bank.lower(), doc_type, url))
    return entries


# Button labels that say nothing about the document, e.g. "Dokümanı İndir" (download)
GENERIC_PHRASES = re.compile(r"dokümanı indir|işaret diliyle gör|\bdinle\b|\bindir\b|tıklayınız"
                             r"|görüntüle|\bpdf\b", re.IGNORECASE)


def link_text(a) -> str:
    """Link text; for generic labels, the text of the nearest informative parent."""
    def clean(t: str) -> str:
        t = GENERIC_PHRASES.sub(" ", t.replace("​", ""))
        return re.sub(r"\s+", " ", t).strip()

    text, node = clean(a.get_text(" ", strip=True) or a.get("title", "")), a
    for _ in range(6):
        if len(text) > 3 or node.parent is None:
            break
        node = node.parent
        text = clean(node.get_text(" ", strip=True))[:200]
    return text


def extract_pdf_links(html: str, base_url: str) -> list[PdfLink]:
    """Unique links whose path ends in .pdf, in page order."""
    soup = BeautifulSoup(html, "html.parser")
    links, seen = [], set()
    for a in soup.find_all("a", href=True):
        url = urljoin(base_url, a["href"].strip())
        if not urlparse(url).path.lower().endswith(".pdf") or url in seen:
            continue   # e.g. Garanti's audio viewer links, which have .pdf only in the query
        seen.add(url)
        links.append(PdfLink(url, link_text(a), len(links)))
    return links


# --------------------------------------------------------------------------- #
# sources.csv and files
# --------------------------------------------------------------------------- #
def load_sources() -> dict[tuple[str, str], dict]:
    if not SOURCES_CSV.exists():
        return {}
    with SOURCES_CSV.open(encoding="utf-8", newline="") as f:
        return {(row["bank"], row["file"]): row for row in csv.DictReader(f)}


def save_sources(rows: dict[tuple[str, str], dict]) -> None:
    SOURCES_CSV.parent.mkdir(parents=True, exist_ok=True)
    with SOURCES_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for key in sorted(rows):
            writer.writerow(rows[key])


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def target_filename(bank: str, doc_type: str, ext: str, url: str,
                    sources: dict[tuple[str, str], dict], used: set[str]) -> str:
    """doc_type.ext, with _2, _3 ... added for further files of the same type.

    A URL that was downloaded before keeps its file name.
    """
    for (b, fname), row in sources.items():
        if b == bank and row["url"] == url:
            return fname
    n = 1
    while True:
        name = f"{doc_type}{'' if n == 1 else f'_{n}'}.{ext}"
        taken = name in used or (bank, name) in sources or (RAW_DIR / bank / name).exists()
        if not taken:
            return name
        n += 1


def find_untracked_files(sources: dict[tuple[str, str], dict]) -> list[Path]:
    """Files in data/raw that sources.csv does not list, probably added by hand."""
    if not RAW_DIR.exists():
        return []
    return [p for p in sorted(RAW_DIR.rglob("*")) if p.is_file()
            and not p.name.startswith(".")
            and (p.parent.name, p.name) not in sources]


# --------------------------------------------------------------------------- #
# Downloading
# --------------------------------------------------------------------------- #
def validate_pdf(resp: requests.Response) -> str | None:
    """Returns a description of the problem, or None for a valid PDF."""
    if not resp.content.startswith(b"%PDF"):
        ctype = resp.headers.get("Content-Type", "?")
        return f"not a PDF (Content-Type: {ctype}, first bytes: {resp.content[:15]!r})"
    return None


def validate_fee_html(html: str) -> str | None:
    tables, tl = html.count("<table"), html.count(" TL")
    if tables == 0:
        return f"no <table> ({tl} x ' TL'); the page may be rendered with JavaScript"
    if tl == 0:
        return f"{tables} tables but no ' TL'"
    return None


def download(client: PoliteClient, sel: Selection, sources: dict, used: set[str]) -> str:
    """Downloads and saves one document; returns a status message."""
    is_html = sel.doc_type == "ucret_tarifesi"
    ext = "html" if is_html else "pdf"
    fname = target_filename(sel.bank, sel.doc_type, ext, sel.url, sources, used)
    used.add(fname)
    path = RAW_DIR / sel.bank / fname
    record = sources.get((sel.bank, fname))

    # On a re-run, send no request if the file is still the one we recorded
    if record and path.exists() and sha256_of(path.read_bytes()) == record["sha256"]:
        return f"skipped (already downloaded): {fname}"
    if path.exists() and not record:
        return f"SKIPPED: {fname} exists but is not in sources.csv (added by hand?)"

    resp = client.get(sel.url)
    problem = None if is_html else validate_pdf(resp)
    if problem:
        return f"NOT SAVED: {problem}"

    data = resp.content
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    warning = validate_fee_html(resp.text) if is_html else None

    sources[(sel.bank, fname)] = {
        "bank": sel.bank, "file": fname, "doc_type": sel.doc_type, "url": sel.url,
        "link_text": sel.link_text, "method": "script",
        "downloaded_at": date.today().isoformat(),
        "size_bytes": len(data), "sha256": sha256_of(data),
    }
    msg = f"downloaded: {fname} ({len(data) / 1024:.0f} KB)"
    return msg + (f"  ⚠️ {warning}" if warning else "")


# --------------------------------------------------------------------------- #
# Per-bank flow
# --------------------------------------------------------------------------- #
def collect_selections(client: PoliteClient, bank: str, entries: list[LinkEntry]) -> list[Selection]:
    """Turns a bank's links.txt entries into the list of documents to download."""
    selections: list[Selection] = []
    # Types listed directly in links.txt override what is matched on the listing page.
    # Direct 'diger' links are added to the matched ones instead.
    direct = {e.doc_type for e in entries if e.doc_type not in ("sozlesme_sayfasi", "diger")}
    for entry in entries:
        if not client.allowed(entry.url):
            print(f"  ⛔ disallowed by robots.txt: {entry.url}")
            continue
        if entry.doc_type != "sozlesme_sayfasi":
            selections.append(Selection(bank, entry.doc_type, entry.url, "(links.txt)"))
            continue
        resp = client.get(entry.url)
        pdf_links = extract_pdf_links(resp.text, resp.url)
        print(f"  {entry.url}\n    → {len(pdf_links)} PDF links found")
        if not pdf_links:
            print("    ⚠️ No PDF links: the page may be rendered with JavaScript")
        for sel in select_candidates(bank, match_pdf_links(pdf_links)):
            if sel.doc_type not in direct:
                selections.append(sel)

    for sel in list(selections):
        if not client.allowed(sel.url):
            print(f"  ⛔ disallowed by robots.txt: {sel.url}")
            selections.remove(sel)
    return selections


def print_selections(selections: list[Selection], all_candidates: bool) -> None:
    found = {s.doc_type for s in selections}
    for sel in selections:
        extra = f"  (+{len(sel.alternatives)} more)" if sel.alternatives else ""
        mark = "?" if sel.uncertain else "✓"
        print(f"    {mark} {sel.doc_type:30} {sel.link_text[:70]}{extra}\n      {sel.url}")
        if sel.uncertain:
            print("      ⚠️ uncertain, will not be downloaded (to accept it, add it to links.txt as a direct link)")
        if all_candidates:
            for alt in sel.alternatives:
                print(f"        - [p{alt.penalty}] {alt.link.text[:70]}\n          {alt.link.url}")
    for doc_type in ALL_DOC_TYPES:
        if doc_type not in found and doc_type != "diger":
            print(f"    ✗ {doc_type:30} not found")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bank", help="process only this bank, e.g. garanti")
    parser.add_argument("--dry-run", action="store_true", help="list the matched links without downloading")
    parser.add_argument("--all-candidates", action="store_true", help="also show the candidates that were not selected")
    args = parser.parse_args()

    if not LINKS_FILE.exists() or not read_links(LINKS_FILE):
        if not LINKS_FILE.exists():
            LINKS_FILE.write_text(LINKS_TEMPLATE, encoding="utf-8")
        print(f"links.txt is missing or empty. Fill in {LINKS_FILE} and run again.")
        return 1

    entries = read_links(LINKS_FILE)
    banks = sorted({e.bank for e in entries})
    if args.bank:
        if args.bank not in banks:
            print(f"'{args.bank}' is not in links.txt. Available: {', '.join(banks)}")
            return 1
        banks = [args.bank]

    sources = load_sources()
    untracked = find_untracked_files(sources)
    if untracked:
        print("Warning: files not listed in sources.csv (left untouched):")
        for p in untracked:
            print(f"  - {p.relative_to(ROOT)}")

    client = PoliteClient()
    manual_banks = []
    for bank in banks:
        print(f"\n=== {bank} ===")
        try:
            selections = collect_selections(client, bank, [e for e in entries if e.bank == bank])
            print_selections(selections, args.all_candidates)
            if args.dry_run:
                continue
            used: set[str] = set()
            for sel in selections:
                status = ("SKIPPED: uncertain, needs confirmation" if sel.uncertain
                          else download(client, sel, sources, used))
                print(f"    {sel.doc_type:30} {status}")
            save_sources(sources)   # after each bank, so an interrupted run loses nothing
        except BlockedError as err:
            print(f"  ⚠️ Blocked ({err}): download {bank} by hand")
            manual_banks.append(bank)
        except requests.RequestException as err:
            print(f"  ⚠️ Request failed: {err}")
            manual_banks.append(bank)

    if manual_banks:
        print(f"\nBanks to download by hand: {', '.join(manual_banks)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
