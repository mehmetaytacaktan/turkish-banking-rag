"""Generates answers with cited sources from the retrieved chunks.

Usage:
    python scripts/answer.py "Garanti'de EFT ücreti ne kadar?"                # local model, free
    python scripts/answer.py "kart aidatı ne kadar?" --bank akbank --dry-run  # print the prompt only
    python scripts/answer.py "..." --llm claude                               # paid, needs API access

Flow: question -> search.py (top 5 chunks) -> LLM -> answer -> source and number checks

The default model runs locally, so it is free and no text leaves the computer. A small model
makes more mistakes, so its answers are checked:
  - The model cites a source as [n]; the code finds the matching line in that chunk.
  - Every number in the answer must appear in the cited sources (check_answer).
The model and prompt were chosen by measurement: 2 models x 2 prompts on 35 questions
(data/eval/grades_*.json).

Prompts and answers are in Turkish, like the documents.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import requests

from search import BANK_ALIASES, Hit, Searcher
from text_norm import fold, tokenize

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "qwen3:4b-instruct"
OLLAMA_CONTEXT = 8192                # tokens; Ollama silently truncates longer requests

CLAUDE_MODEL = "claude-opus-5-6"
PRICE_IN, PRICE_OUT = 4.00, 20.00    # USD per million tokens; update together with CLAUDE_MODEL
MAX_TOKENS = 16000                   # includes thinking tokens

SOURCES_CSV = Path(__file__).resolve().parent.parent / "data" / "sources.csv"

NOT_FOUND = "Bu bilgi elimdeki dokümanlarda yok"
MARK = re.compile(r"\[(\d+)\]")
ONES = {w: n for n, w in enumerate("bir iki uc dort bes alti yedi sekiz dokuz".split(), 1)}
TENS = {w: n * 10 for n, w in enumerate("on yirmi otuz kirk elli altmis yetmis seksen doksan".split(), 1)}

SYSTEM_PROMPT = """\
Türk bankalarının ücret tarifeleri ve sözleşmeleri hakkında soruları cevaplayan bir asistansın.
Kullanıcı, cevabına güvenip para harcayacak veya bir hakkını kullanacak; bu yüzden eksik bir
cevap da yanlış bir cevap kadar zararlıdır.

- Yalnızca verilen arama sonuçlarına dayan. Kendi genel bilgini kullanma.
- Cevap sonuçlarda yoksa bunu ilk cümlede açıkça söyle: "Bu bilgi elimdeki dokümanlarda yok."
  Yakın ama farklı bir bilgiyi (başka banka, başka ürün, başka kanal) cevap yerine koyma.
- Soruda banka belirtilmemişse her tutarın hangi bankaya ait olduğunu yaz.
- Cevabı değiştiren koşulları atlama: süre sınırı, tutar aralığı, kanal (mobil/şube), vergi
  (BSMV dahil/hariç), istisna.
- Kaynaklar birbiriyle çelişiyorsa ikisini de tarihleriyle belirt, birini sessizce seçme.
- Başlığında "ÖRNEK DEĞER" yazan sonuçlardaki rakamlar temsilîdir, gerçek ücret diye sunma.
- Önce doğrudan cevabı ver, sonra koşulları. Türkçe, kısa ve sade yaz; en fazla birkaç cümle.
"""

# Claude's API adds the citations itself; the local model is asked to write them.
CITE_RULE = """\
- Her cümlenin sonuna dayandığı kaynağın numarasını köşeli parantezle yaz: [1] veya [2][3].
  Kaynak metnini kopyalama, ayrıca kaynak listesi yazma.
"""

# Alternative prompt (--prompt kanit, "evidence"): copy the source line first, then answer.
# With Qwen it removed all wrong answers, but the model often said "not found" with the text
# right in front of it, so it is not the default.
LOCAL_PROMPT = """\
Türk bankalarının ücret ve sözleşme metinlerinden soru cevaplıyorsun.
Sana numaralı kaynaklar ve bir soru verilecek. Sırayla şunları yap:

1. "kanit": Soruya en yakın cümle veya satırları kaynaktan AYNEN kopyala (en az 1, en fazla 3).
   Banka, ürün, işlem türü ve kanal soruyla aynı olsun. Tutar aralığı varsa sorudaki tutarın
   düştüğü satırı seç. Süre, sınır veya istisna başka bir cümledeyse onu da kopyala.
2. "bulundu": Kopyaladığın satırlar tam olarak sorulan şeyi cevaplıyorsa true. Başka bir ürünü,
   bankayı veya ücreti anlatıyorsa false. Tahmin etme; yanlış cevap, cevap vermemekten kötüdür.
3. "cevap": Yalnızca kopyaladığın kanıta dayanarak 1-3 kısa cümleyle Türkçe cevap ver.
   Tutarı, BSMV'nin dahil olup olmadığını ve koşulları yaz. Kanıtta olmayan bir şey ekleme.
"""
# minItems=1: when the evidence could be empty, the model said "not found" to every question.
LOCAL_SCHEMA = {                     # Ollama enforces this structure and keeps the field order
    "type": "object",
    "properties": {
        "kanit": {"type": "array", "minItems": 1, "maxItems": 3, "items": {
            "type": "object",
            "properties": {"kaynak": {"type": "integer"}, "metin": {"type": "string"}},
            "required": ["kaynak", "metin"]}},
        "bulundu": {"type": "boolean"},
        "cevap": {"type": "string"},
    },
    "required": ["kanit", "bulundu", "cevap"],
}


@dataclass
class Citation:
    hit: Hit
    quote: str


@dataclass
class Answer:
    text: str                                         # contains [1], [2] marks
    citations: list[Citation] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    cost_usd: float = 0.0


# --------------------------------------------------------------------------- #
# Shared: preparing the chunks for the model
# --------------------------------------------------------------------------- #
def load_download_dates() -> dict[str, str]:
    with SOURCES_CSV.open(encoding="utf-8") as f:
        return {f"{r['bank']}/{r['file']}": r["downloaded_at"] for r in csv.DictReader(f)}


def split_for_citation(chunk: dict) -> list[str]:
    """Splits a chunk into quotable pieces: rows for fee tables, sentences for contracts.

    The API cites whole blocks, so a chunk sent as one block would be quoted in full.
    """
    pattern = r"\n(?=- )" if chunk["chunk_type"] == "fee_table" else r"\n+|(?<=[a-zçğıöşü)]\.)\s+(?=[A-ZÇĞİÖŞÜ])"
    return [piece.strip() for piece in re.split(pattern, chunk["text"]) if piece.strip()]


def source_title(chunk: dict, dates: dict[str, str]) -> str:
    c, title = chunk, chunk["context"]
    if date := dates.get(c["source_file"]):
        title += f" | indirilme: {date}"
    if c["is_example"]:
        title += " | ÖRNEK DEĞER"
    return title


# --------------------------------------------------------------------------- #
# Local model (Ollama)
# --------------------------------------------------------------------------- #
def build_prompt(question: str, hits: list[Hit]) -> str:
    dates = load_download_dates()
    sources = [f"[{n}] {source_title(h.chunk, dates)}\n{h.chunk['text']}" for n, h in enumerate(hits, 1)]
    return "ARAMA SONUÇLARI\n\n" + "\n\n".join(sources) + f"\n\nSORU: {question}"


def best_quote(chunk: dict, sentence: str) -> str:
    """The line that shares the most numbers with the answer sentence, then the most words."""
    words, numbers = set(tokenize(sentence)), extract_numbers(sentence)
    return max(split_for_citation(chunk),
               key=lambda p: (len(numbers & extract_numbers(p)), len(words & set(tokenize(p)))))


def parse_marked_text(text: str, hits: list[Hit]) -> Answer:
    """Links the model's [n] marks to the chunks and renumbers them in order of use."""
    if text.strip().startswith(NOT_FOUND):              # the explanation that follows is confusing
        return Answer(NOT_FOUND + ".")
    text = re.sub(r"\[(\d+(?:\s*,\s*\d+)+)\]",                     # [1, 2] -> [1][2]
                  lambda m: "".join(f"[{n.strip()}]" for n in m[1].split(",")), text.strip())
    citations, numbers, warnings = [], {}, []
    # Adding a rule to the prompt made other answers worse (grades_qwen_son.json), so warn instead
    if NOT_FOUND in text:
        warnings.append('Model hem cevap verdi hem "dokümanlarda yok" dedi; kaynağı kontrol edin')

    def renumber(match: re.Match) -> str:
        n = int(match[1])
        if not 1 <= n <= len(hits):
            warnings.append(f"Model olmayan bir kaynağı gösterdi: [{n}]")
            return ""
        if n not in numbers:
            before = MARK.sub("", text[:match.start()]).rstrip(" .\n")
            sentence = re.split(r"\n|(?<=[.!?])\s", before)[-1]
            citations.append(Citation(hits[n - 1], best_quote(hits[n - 1].chunk, sentence)))
            numbers[n] = len(citations)
        return f"[{numbers[n]}]"

    return Answer(MARK.sub(renumber, text), citations, warnings)


def find_quote(chunk: dict, quote: str) -> str | None:
    """Finds the source text that the model copied, or None if it is not in the chunk.

    Small models change punctuation or a word or two while copying. A match needs all of the
    numbers and 80% of the words.
    """
    words, numbers = set(tokenize(quote)), extract_numbers(quote)
    if not words:
        return None
    pieces = split_for_citation(chunk)
    # the model may have copied several consecutive sentences
    windows = [" ".join(pieces[i:i + n]) for n in (1, 2, 3) for i in range(len(pieces) - n + 1)]
    for text in windows:
        if numbers <= extract_numbers(text) and len(words & set(tokenize(text))) >= 0.8 * len(words):
            return text
    return None


def parse_local(data: dict, hits: list[Hit]) -> Answer:
    """Turns the model's JSON into an Answer; an answer without verified evidence is hidden."""
    if not data["bulundu"]:
        return Answer(NOT_FOUND + ".")
    citations = []
    for item in data["kanit"]:
        # the model may mix up source numbers: try the chunk it named first, then the others
        order = sorted(range(len(hits)), key=lambda i: i != item["kaynak"] - 1)
        for i in order:
            if quote := find_quote(hits[i].chunk, item["metin"]):
                if all(quote != c.quote for c in citations):
                    citations.append(Citation(hits[i], quote))
                break
    if not citations:
        return Answer(NOT_FOUND + ".", warnings=["Modelin gösterdiği kanıt kaynaklarda bulunamadı, "
                                                 f"cevabı gizlendi: {data['cevap']}"])
    marks = "".join(f"[{n}]" for n in range(1, len(citations) + 1))
    return Answer(f"{data['cevap'].strip()} {marks}", citations)


def ask_ollama(question: str, hits: list[Hit], model: str = OLLAMA_MODEL,
               prompt: str = "ilk") -> Answer:
    """prompt="ilk" (first): plain text with [n] marks; "kanit" (evidence): quote, then answer, as JSON."""
    quote_first = prompt == "kanit"
    request = {
        "model": model,
        "stream": False,
        "messages": [{"role": "system", "content": LOCAL_PROMPT if quote_first else SYSTEM_PROMPT + CITE_RULE},
                     {"role": "user", "content": build_prompt(question, hits)}],
        # temperature=0 minimises randomness, though answers can still vary slightly
        "options": {"temperature": 0, "num_ctx": OLLAMA_CONTEXT, "num_predict": 1000 if quote_first else 600},
    }
    if quote_first:
        request["format"] = LOCAL_SCHEMA
    response = requests.post(OLLAMA_URL, timeout=300, json=request)
    if response.status_code == 404:
        raise RuntimeError(f"Model kurulu değil: ollama pull {model}")
    if response.status_code == 500 and "repeat limit" in response.text:
        return Answer(NOT_FOUND + ".", warnings=["Model aynı kelimeyi tekrarlayıp takıldı"])
    response.raise_for_status()
    data = response.json()
    cut_off = data.get("done_reason") == "length"
    if quote_first:
        if cut_off:                                    # the JSON is incomplete
            return Answer(NOT_FOUND + ".", warnings=["Modelin cevabı uzunluk sınırında kesildi"])
        return parse_local(json.loads(data["message"]["content"]), hits)
    answer = parse_marked_text(data["message"]["content"], hits)
    if cut_off:
        answer.warnings.append("Cevap uzunluk sınırında yarıda kesildi")
    return answer


# --------------------------------------------------------------------------- #
# Claude API (optional, paid)
# --------------------------------------------------------------------------- #
def build_content(question: str, hits: list[Hit]) -> list[dict]:
    dates = load_download_dates()
    results = [{
        "type": "search_result",
        "source": h.chunk["url"] or h.chunk["source_file"],    # manually added files have no URL
        "title": source_title(h.chunk, dates),
        "content": [{"type": "text", "text": t} for t in split_for_citation(h.chunk)],
        "citations": {"enabled": True},
    } for h in hits]
    return results + [{"type": "text", "text": f"Soru: {question}"}]


def parse_response(response, hits: list[Hit]) -> Answer:
    """Joins the text blocks and numbers each distinct citation."""
    if response.stop_reason == "refusal":
        raise RuntimeError("Model soruyu cevaplamayı reddetti")
    if response.stop_reason == "max_tokens":
        raise RuntimeError("Cevap yarıda kesildi: MAX_TOKENS'ı artırın")

    text, citations, numbers = "", [], {}
    for block in response.content:
        if block.type != "text":                       # e.g. thinking blocks
            continue
        text += block.text
        marks = []
        for cite in block.citations or []:
            key = (cite.search_result_index, cite.start_block_index, cite.end_block_index)
            if key not in numbers:
                citations.append(Citation(hits[cite.search_result_index], cite.cited_text))
                numbers[key] = len(citations)
            marks.append(f"[{numbers[key]}]")
        if marks:
            text += " " + "".join(dict.fromkeys(marks))

    usage = response.usage
    cost = (usage.input_tokens * PRICE_IN + usage.output_tokens * PRICE_OUT) / 1_000_000
    return Answer(text.strip(), citations, cost_usd=cost)


def ask_claude(question: str, hits: list[Hit]) -> Answer:
    import anthropic                                   # only needed for --llm claude

    response = anthropic.Anthropic().beta.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        output_config={"effort": "medium"},
        messages=[{"role": "user", "content": build_content(question, hits)}],
        # If the safety filter wrongly refuses a question, a fallback model answers it.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    return parse_response(response, hits)


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
def extract_numbers(text: str) -> set[str]:
    """Makes numbers comparable: "8.300,00" and "8300" are the same."""
    out = set()
    for raw in re.findall(r"\d+(?:[.,]\d+)*", text):
        if re.fullmatch(r"\d{1,3}(\.\d{3})+(,\d+)?", raw):         # dots separate thousands
            raw = raw.replace(".", "")
        raw = raw.replace(",", ".")
        out.add(raw.rstrip("0").rstrip(".") if raw.count(".") == 1 else raw)
    return out


def written_numbers(text: str) -> set[str]:
    """Contracts also spell numbers out: "on dört gün" (fourteen days) -> 14."""
    pattern = rf"\b({'|'.join(TENS)})(?:\s*({'|'.join(ONES)}))?\b|\b({'|'.join(ONES)})\b"
    return {str(TENS.get(t, 0) + ONES.get(o or single, 0))
            for t, o, single in re.findall(pattern, fold(text))}


def check_answer(question: str, answer: Answer) -> list[str]:
    """Errors that code can detect.

    A number taken from the wrong row of a cited source is not caught here; evaluate_answers.py
    measures that.
    """
    if not answer.citations:
        return [] if NOT_FOUND in answer.text else ["Cevap hiçbir kaynağa dayanmıyor"]
    known = extract_numbers(question)
    for cite in answer.citations:
        # Check the whole chunk, not just the quoted line: over three Qwen runs, false warnings
        # fell from 22 to 1, while the wrong answers caught fell from 7 to 2.
        source = cite.hit.chunk["context"] + " " + cite.hit.chunk["text"]
        known |= extract_numbers(source) | written_numbers(source)
    unknown = extract_numbers(MARK.sub("", answer.text)) - known
    if not unknown:
        return []
    return ["Kaynaklarda geçmeyen rakam: " + "; ".join(n.replace(".", ",") for n in sorted(unknown))]


BACKENDS = {"local": ask_ollama, "claude": ask_claude}


def answer_question(question: str, hits: list[Hit], llm: str = "local", **options) -> Answer:
    """options: model and prompt, for the local backend."""
    answer = BACKENDS[llm](question, hits, **options)
    answer.warnings += check_answer(question, answer)
    return answer


# --------------------------------------------------------------------------- #
def print_answer(answer: Answer) -> None:
    print(f"\n{answer.text}\n")
    if answer.citations:
        print("Sources")
    for n, cite in enumerate(answer.citations, 1):
        c = cite.hit.chunk
        page = f", p.{c['page_start']}" if c["page_start"] else ""
        quote = " ".join(cite.quote.split())
        print(f"[{n}] {c['context']}{page}\n    “{quote[:300]}{'…' if len(quote) > 300 else ''}”")
        print(f"    {c['url'] or c['source_file']}")
    for warning in answer.warnings:
        print(f"\n⚠️  {warning}")
    if answer.cost_usd:
        print(f"\nCost: ${answer.cost_usd:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Answers questions from the bank documents.")
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=5, help="number of chunks given to the LLM")
    parser.add_argument("--bank", choices=sorted(BANK_ALIASES))
    parser.add_argument("--llm", choices=sorted(BACKENDS), default="local")
    parser.add_argument("--dry-run", action="store_true", help="print the prompt without calling the model")
    args = parser.parse_args()

    hits = Searcher().search(args.question, k=args.k, bank=args.bank)
    if args.dry_run:
        print(SYSTEM_PROMPT + CITE_RULE + "\n" + build_prompt(args.question, hits))
        return
    try:
        print_answer(answer_question(args.question, hits, args.llm))
    except requests.ConnectionError:
        sys.exit("Ollama is not running: brew services start ollama")
    except RuntimeError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
