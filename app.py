"""Streamlit demo (the interface is in Turkish, like the documents).

Usage:
    streamlit run app.py        # needs Ollama: brew services start ollama

Two tabs: "Soru sor" (ask) answers with RAG, and "Ücret listesi" (fee list) shows the fee
rows in full, without an LLM.
"""

import sys
from pathlib import Path

import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "scripts"))

from answer import NOT_FOUND, OLLAMA_MODEL, Answer, answer_question  # noqa: E402
from fee_list import (closest_rows, drop_repeats, filter_rows, group_rows,  # noqa: E402
                      is_list_question, load_fee_rows, simplify)
from search import Hit, Searcher  # noqa: E402

BANKS = {"": "Tüm bankalar", "akbank": "Akbank", "garanti": "Garanti BBVA",
         "isbank": "İş Bankası", "yapikredi": "Yapı Kredi"}
EXAMPLES = {                           # button label -> question
    "Garanti kiralık kasa": "Garanti'de büyük kiralık kasa yıllık ne kadar?",
    "Yapı Kredi ekstre itirazı": "Yapı Kredi kredi kartı ekstresine kaç gün içinde itiraz edebilirim?",
    "İş Bankası kredi sigortası": "İş Bankası'ndan kredi çekerken sigorta yaptırmak zorunda mıyım?",
}


@st.cache_resource(show_spinner="Arama modelleri yükleniyor (ilk açılışta biraz sürer)…")
def load_searcher() -> Searcher:
    """Loads the models once per server instead of once per question."""
    searcher = Searcher()
    searcher.search("ısınma")          # the reranker loads on the first search, so trigger it now
    return searcher


@st.cache_data
def cached_fee_rows(bank: str) -> list[dict]:
    return load_fee_rows(bank)


def escape(text: str) -> str:
    """Keeps characters such as *, $ and _ in source text from being read as Markdown."""
    return "".join("\\" + c if c in r"\`*_{}[]<>#$~|" else c for c in " ".join(text.split()))


def show_source(hit: Hit, title: str, text: str) -> None:
    chunk = hit.chunk
    page = f" · sayfa {chunk['page_start']}" if chunk["page_start"] else ""
    st.markdown(f"**{title} {escape(chunk['context'])}**{page}")
    st.markdown(f"> {escape(text.removeprefix('- '))}")
    if chunk["url"]:
        st.markdown(f"[Bankanın sayfasında aç](<{chunk['url']}>)")


def show_answer(answer: Answer, hits: list[Hit]) -> None:
    if answer.text.startswith(NOT_FOUND):
        st.info(answer.text)
    else:
        st.markdown(answer.text.replace("$", "\\$").replace("~", "\\~"))
    for warning in answer.warnings:
        st.warning(warning)

    if answer.citations:
        st.subheader("Kaynaklar")
        for n, cite in enumerate(answer.citations, 1):
            show_source(cite.hit, f"[{n}]", cite.quote)
    with st.expander("Modelin okuduğu parçalar"):
        for n, hit in enumerate(hits, 1):
            text = hit.chunk["text"]
            show_source(hit, f"{n}.", text[:500] + ("…" if len(text) > 500 else ""))


def ask_tab() -> None:
    searcher = load_searcher()

    for column, (label, example) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
        if column.button(label, width="stretch"):
            st.session_state.question = example       # fills the input before the form is drawn
            st.session_state.run = True

    with st.form("soru"):
        question = st.text_input("Sorunuz", key="question", max_chars=300)
        bank = st.selectbox("Banka", BANKS, format_func=BANKS.get,
                            help="Soruda banka adı geçiyorsa seçmeniz gerekmez.")
        submitted = st.form_submit_button("Sor", type="primary")

    if not (submitted or st.session_state.pop("run", False)):
        if "last" in st.session_state:                # keep the answer when the other tab is used
            show_result(*st.session_state.last)
        return
    st.session_state.pop("last", None)
    if not question.strip():
        st.warning("Önce bir soru yazın.")
        return
    try:
        with st.spinner("Dokümanlarda aranıyor ve cevap yazılıyor…"):
            hits = searcher.search(question, bank=bank or None)
            answer = answer_question(question, hits)
    except requests.ConnectionError:
        st.error("Ollama çalışmıyor. Terminalde şunu çalıştırın: `brew services start ollama`")
        return
    except (RuntimeError, requests.RequestException) as e:
        st.error(f"Cevap üretilemedi: {e}")
        return
    st.session_state.last = (question, answer, hits)
    show_result(question, answer, hits)


def show_result(question: str, answer: Answer, hits: list[Hit]) -> None:
    if is_list_question(question):
        st.info("Bütün ücretleri görmek için **Ücret listesi** sekmesini kullanın. Buradaki cevap "
                "yalnızca bulunan ilk 5 parçaya dayanır, liste eksik olabilir.")
    show_answer(answer, hits)


def fee_tab() -> None:
    names = {bank: name for bank, name in BANKS.items() if bank}
    left, right = st.columns(2)
    bank = left.selectbox("Banka", names, format_func=names.get, key="fee_bank")
    rows = cached_fee_rows(bank)
    categories = list(dict.fromkeys(r["kategori"] for r in rows))
    category = right.selectbox("Kategori", categories, index=None, key=f"fee_category_{bank}",
                               placeholder="Kategori seçin")
    text = st.text_input("Listede ara", placeholder="örn. bonus gold", key="fee_text",
                         help="Kategori seçmezseniz bankanın bütün ücretlerinde arar.")
    if not category and not text.strip():
        st.info("Bir kategori seçin veya aramak için bir kelime yazın.")
        return
    found = filter_rows(rows, category or "", text)
    if not found:
        found = closest_rows(rows, category or "", text)
        if not found:
            st.warning("Bu aramaya uyan ücret bulunamadı.")
            return
        st.info("Kelimelerin hepsini içeren ücret yok, en yakın sonuçlar gösteriliyor.")
    groups = group_rows(found)
    st.caption(f"{len(groups)} bölümde {len(found)} ücret. Bankanın sayfasından alındı, "
               "yapay zeka kullanılmadı.")
    few = len(groups) <= 3
    for title, members in groups.items():
        table, date = drop_repeats(simplify(members))
        # The key includes the search, so a new search resets which sections are open
        with st.expander(f"{escape(title)} ({len(members)})", expanded=few,
                         key=f"fee_{bank}_{category}_{text}_{title}"):
            st.dataframe(table, hide_index=True, width="stretch", height="content")
            if date:
                st.caption(f"Güncelleme: {date}")


def main() -> None:
    st.set_page_config(page_title="Banka Doküman Asistanı", page_icon="🏦")
    st.title("Banka Doküman Asistanı")
    st.caption("4 bankanın ücret tarifesi ve sözleşmelerinden kaynak göstererek cevap verir. "
               f"Bu bilgisayarda çalışır ({OLLAMA_MODEL}). Küçük bir model olduğu için yanılabilir: "
               "karar vermeden önce kaynağa bakın.")
    ask, fees = st.tabs(["Soru sor", "Ücret listesi"])
    with fees:                         # drawn first, so it is usable while the models load
        fee_tab()
    with ask:
        ask_tab()


if __name__ == "__main__":
    main()
