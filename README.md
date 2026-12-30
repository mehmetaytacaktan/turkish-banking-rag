# Turkish Banking RAG

A question-answering system over the fee schedules and contracts of four Turkish banks. It answers in Turkish and **cites the source of every answer**. Everything, including the language model, runs locally on free models.

![Question screen: an answer with its sources below](docs/soru-sor.jpg)

*The interface is in Turkish because the documents and their readers are. Here the user asks a question and gets an answer with links to the bank's own page.*

## Why

Bank fees are spread over tables with hundreds of rows, and the conditions are buried in long contracts. A general-purpose language model may answer with an outdated or invented number. This system finds the relevant text first, bases the answer on it, and shows the source so the reader can check it.

## How it works

```mermaid
flowchart LR
    A[25 documents<br>HTML + PDF] --> B[2,409 chunks]
    B --> C[BM25<br>keyword search]
    B --> D[Embeddings<br>semantic search]
    Q([Question]) --> C & D
    C & D --> E[Merge<br>with RRF]
    E --> F[Reranker<br>top 20 → top 5]
    F --> G[Qwen3 4B]
    G --> H[Source and<br>number checks]
    H --> I([Answer with sources])
```

| Step | What it does | Code |
|---|---|---|
| Collect | Downloads the documents, respecting `robots.txt` and pausing between requests | [collect.py](scripts/collect.py) |
| Chunk | Splits fee tables with their headings, and contracts at section boundaries | [ingest.py](scripts/ingest.py), [fee_tables.py](scripts/fee_tables.py), [pdf_chunks.py](scripts/pdf_chunks.py) |
| Search | Merges BM25 and `multilingual-e5-base` results | [search.py](scripts/search.py) |
| Rerank | `bge-reranker-v2-m3` reads the top 20 candidates together with the question | [rerank.py](scripts/rerank.py) |
| Answer | The local model writes the answer; code checks its sources and numbers | [answer.py](scripts/answer.py) |
| Interface | Streamlit app | [app.py](app.py) |

## Results

### Does search find the right text?

On the 30 questions that the documents can answer:

| Search | Ranked first | In the top 5 | MRR |
|---|---|---|---|
| BM25 + embeddings | 60% | 83% | 0.68 |
| **+ reranker** | **67%** | **90%** | **0.79** |

### Is the answer correct?

On all 35 questions, including 5 that the documents cannot answer:

| System | Correct | Incomplete | Wrong | "Not found" |
|---|---|---|---|---|
| Gemma 3 4B | 14 | 5 | 14 | 2 |
| Qwen3 4B | 17 | 8 | 4 | 6 |
| Qwen3 4B, prompt that quotes first | 17 | 2 | 0 | 16 |
| **Qwen3 4B + reranker** (in use) | **20** | 5 | 6 | 4 |

"Not found" counts the questions where the model said the documents had no answer although they did. Saying so for a question that really has no answer counts as correct.

**How to read these numbers.** The test set is small, and the settings were compared on that same set, so the results are useful for comparing options but are not a reliable estimate of accuracy. The questions and grades were prepared with the help of an AI assistant, and a manual review of the answer key is still in progress. All answers and grades are in [data/eval](data/eval).

## Key decisions

- **Two kinds of search.** BM25 catches exact terms such as "EFT" and "BSMV"; embeddings catch the same meaning in different words.
- **Not every question goes to the language model.** For "all card fees", the model sees only 5 chunks and returns an incomplete list. A separate screen shows all 2,540 fee rows straight from the tables.
- **The most cautious setup was not chosen.** The prompt that quotes first made no wrong answers but left 16 answerable questions unanswered. It could be the better choice where mistakes are expensive.
- **Warnings are measured too.** The first number check raised 22 false warnings over three Qwen runs. Checking the whole source chunk cut that to 1, but the wrong answers it caught also fell from 7 to 2.

![Fee list screen: fees grouped by card family](docs/ucret-listesi.jpg)

*The fee list: every row of a bank's fee page, searchable and grouped by section, with no language model involved.*

## Known limits

- The small model can confuse similar fees. It answered one question about a money transfer with the SWIFT fee.
- In most of the errors the right text had been found, but the model misread it or did not use it.
- The absence of a warning does not mean that the answer is correct.
- It does not remember earlier questions, and comparisons between banks have not been measured.
- Fees come from pages downloaded on 21 December 2026 and are not updated automatically.

## Names used in the code and data

Document types, grades and a few labels are Turkish:

| Name | Meaning |
|---|---|
| `ucret_tarifesi` | fee schedule |
| `bireysel_musteri_sozlesmesi` | retail customer agreement |
| `kredi_karti_sozlesmesi` | credit card agreement |
| `tuketici_kredisi_sozlesmesi` | consumer loan agreement |
| `tuketici_kredisi_bilgi_formu` | consumer loan pre-contract information form |
| `dogru` / `eksik` / `yanlis` / `yok` | correct / incomplete / wrong / "not found" |
| `ilk` / `kanit` | the two prompts: the first one / the one that quotes evidence first |

## About this repository

This repository presents the work; it is not a ready-to-run package. The documents are the banks' copyright and are not included, but their links are in [sources.csv](data/sources.csv). The project is not affiliated with the banks and does not give financial advice.

**Built with** Python, Ollama, sentence-transformers, rank-bm25, PyMuPDF, BeautifulSoup and Streamlit.
