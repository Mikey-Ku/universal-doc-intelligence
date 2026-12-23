<h1 align="center">Universal Document Intelligence</h1>

<p align="center">
  <strong>Ask a question about a long PDF or SEC filing and get an answer with the page it came from, or a plain "the document does not say".</strong>
</p>

<p align="center">
  <a href="https://github.com/Mikey-Ku/universal-doc-intelligence/actions/workflows/eval-gate.yml"><img src="https://github.com/Mikey-Ku/universal-doc-intelligence/actions/workflows/eval-gate.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <a href="https://mikey-ku.github.io/universal-doc-intelligence/"><img src="https://img.shields.io/badge/demo-GitHub%20Pages-24427a" alt="Live demo"></a>
  <img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT">
</p>

<p align="center">
  <a href="https://mikey-ku.github.io/universal-doc-intelligence/"><img src="docs/img/demo-desktop.png" width="960" alt="The demo page: five result tiles across the top, the list of 35 test questions on the left, the selected question in the middle with the cited answer, the judge's verdict, the no-retrieval answer beside it and the five pages retrieved, and the retrieval strategy comparison on the right"></a>
</p>

A language model asked about a company's latest annual report from memory either declines or gets the figures wrong. This project is a retrieval-augmented generation (RAG) system that reads the document first: it splits PDFs and SEC HTML filings into pages, finds the passages that match the question with hybrid search (BM25 keywords plus embeddings), and has the model answer only from those passages, citing pages as `[p.23]`. Most of the work went into the evaluation: every question is also asked with no retrieval, retrieval and answers are scored separately, every score carries a bootstrap confidence interval, and CI recomputes the published numbers on every push.

**[Open the live demo](https://mikey-ku.github.io/universal-doc-intelligence/)** to browse all 35 test questions: the stored answer, the pages it cited (linked to the source PDF page), the pages it retrieved, and the judge's verdict next to the no-retrieval answer. It is built from the committed run, so it makes no API calls.

## Highlights

<table>
  <tr>
    <td align="center"><h3>94.3% vs 38.6%</h3>answer score with retrieval vs the same model without it, 35 questions, a partial answer counts half</td>
    <td align="center"><h3>31 / 35 vs 11 / 35</h3>answers fully correct with vs without retrieval (88.6% vs 31.4%)</td>
    <td align="center"><h3>87.1%</h3>of answerable questions had a gold page in the top 5 retrieved (27 of 31)</td>
  </tr>
  <tr>
    <td align="center"><h3>0 invented pages</h3>all 31 answers that cite a page cite one the model was actually shown</td>
    <td align="center"><h3>4 / 4</h3>unanswerable questions declined (too few to call it a rate)</td>
    <td align="center"><h3>1.26 s</h3>average time per question, $0.000369 generation cost each, 35 questions (this run; the sweep below is a separate run)</td>
  </tr>
</table>

Answers are graded by an LLM judge (`gpt-4o-mini`, temperature 0) against a reference answer as correct, partial or incorrect. The lift over the no-retrieval baseline is +55.7 points, paired bootstrap 95% CI [38.6, 72.9]. Sources: [`evals/results/latest.json`](evals/results/latest.json) (the run, commit `f52478f`) and [`evals/results/offline_check.json`](evals/results/offline_check.json) (verdict counts and the paired test, written by `evals/offline_gate.py`).

## How it works

```mermaid
flowchart LR
  D[PDF or SEC .htm] --> I[Ingest<br>pages, section anchors]
  I --> C[Chunk<br>512-token windows]
  C --> E[Embed<br>text-embedding-3-large]
  E --> S[(Chroma<br>one collection per document)]
  C --> B[BM25 index]
  Q[Question] --> H{Hybrid retrieval<br>reciprocal rank fusion}
  S --> H
  B --> H
  H --> G[gpt-4o-mini<br>answer from passages only]
  G --> A["Answer with [p.N] citations<br>or 'not in the document'"]
```

1. **Ingest.** `pypdf` reads PDF pages. SEC inline-XBRL `.htm` filings have no pages, so they are split into synthetic pages with section anchors such as "Item 1A" (`src/docintel/ingest.py`).
2. **Chunk and index.** Pages become 512-token windows with 64 tokens of overlap, embedded into a per-document Chroma collection and indexed for BM25 (`chunk.py`, `store.py`).
3. **Retrieve.** Dense and BM25 results are fused by rank with reciprocal rank fusion (k = 60), so cosine and BM25 scores never need to share a scale. An optional reranker reorders a wider pool (`retrievers.py`).
4. **Answer.** The model answers at temperature 0 from the top 5 passages only, cites pages, and says so when the passages do not contain the answer (`generate.py`).
5. **Serve.** A FastAPI REST API (`/query`, `/index`, `/collections`) returns the answer, citations, retrieved chunks, latency, cost and a span trace; a chat UI at `/` highlights the cited pages (`api.py`, `service.py`, `tracing.py`).

## How well it works

Same 35 questions over 4 documents (Apple FY2023 10-K, 80 pages; the RAG paper, 19; the Bitcoin whitepaper, 9; GitLab FY2026 10-K from SEC EDGAR, 148 synthetic pages), top 5 passages, only the retrieval strategy changes. From [`evals/results/leaderboard.md`](evals/results/leaderboard.md), sweep `20260724T230232Z`.

| Strategy | Gold page in top 5 (31 answerable) | Answer score (35), 95% CI | vs dense, paired bootstrap | Avg latency |
|---|---|---|---|---|
| No retrieval (baseline) | n/a | 38.6% | | |
| Dense (embeddings) | 77.4% | 87.1% [75.7, 95.7] | | 1.23 s |
| BM25 (keywords) | 64.5% | 87.1% [77.1, 95.7] | +0.0, p = 1.0 | 0.92 s |
| **Hybrid (default)** | **87.1%** | **94.3%** [88.6, 98.6] | +7.1, p = 0.193 | 1.24 s |
| Hybrid + rerank | 93.5% | 94.3% [87.1, 100.0] | +7.1, p = 0.169 | 2.34 s |

**Hybrid is not shown to beat dense.** The +7.1 point gap has p = 0.193, and the retrieval gap (27 vs 24 hits out of 31) is too small to be significant at this size either. Hybrid is the default in the API, the CLI and the eval because it scored higher on both, which is weak evidence; settling it needs a larger question set. Reranking finds more gold pages but nearly doubles latency, so it stays optional.

More in [`docs/technical_notes/evaluation-report.md`](docs/technical_notes/evaluation-report.md): per-document lift (the Apple 10-K baseline is 18.2%, the well-known Bitcoin paper 68.8%), a chunk-size sweep, and two metrics that turned out to be broken and how they were fixed.

## What CI checks, and what it does not

Every push runs [`eval-gate.yml`](.github/workflows/eval-gate.yml) with no API key and no spend:

| Check | What it catches |
|---|---|
| Ruff and pytest (all mocked) | Lint errors and broken units |
| `evals/offline_gate.py` | Throws away the committed summary and rebuilds every number from the 35 stored answers, retrieved pages and judge verdicts with the current code (citation parser, retrieval metrics, scoring, confidence intervals). Fails if any number drops below the committed value or the bars in `evals/thresholds.json`, or if `leaderboard.md` no longer matches `leaderboard.json`. |
| `evals/bm25_check.py --fetch` | Downloads the four public documents (pinned by SHA-256), re-chunks and re-indexes them, and re-runs BM25 retrieval on all 35 questions. It reproduces the leaderboard's BM25 row exactly (20 of 31 hits, [`bm25_offline.json`](evals/results/bm25_offline.json)) and fails on any drop. |

**Not checked on push:** whether a change makes the model's answers, or dense and hybrid retrieval, worse. That needs OpenAI calls. [`live-eval.yml`](.github/workflows/live-eval.yml) re-runs the whole eval against the thresholds when started by hand from the Actions tab, and only if an `OPENAI_API_KEY` repository secret is set.

## Quick start

```bash
uv sync --extra dev
cp .env.example .env               # add OPENAI_API_KEY (and SEC_USER_AGENT for EDGAR)

uv run python evals/bm25_check.py --fetch     # download the 4 eval documents into data/raw/ (free)
uv run python -m docintel.pipeline --index data/raw/apple-10k.pdf
uv run python -m docintel.pipeline "What were Apple's total net sales in fiscal 2023?"
uv run uvicorn docintel.api:app --reload      # API and chat UI at http://127.0.0.1:8000
```

The CLI uses hybrid retrieval by default; `--strategy dense` or `--strategy bm25` picks another.

No key needed for these:

```bash
uv run pytest && uv run ruff check .
uv run python evals/offline_gate.py           # recompute the committed scores
uv run python scripts/build_demo.py && python -m http.server -d site 8000   # the demo page
```

The full evaluation calls OpenAI: `evals/run_eval.py --strategy hybrid --faithfulness` (one config), `evals/sweep.py` (all four strategies), `evals/chunk_sweep.py`, `evals/robustness.py` (prompt-injection probes). One 35-question run measured $0.0129 in generation cost; judge and embedding calls come on top and are not counted.

## Limits

- **The no-retrieval baseline is a floor, not a rival.** The model has never seen the newer filings, so it is expected to lose there. A stronger comparison (the whole document in a long context window) is planned, not run.
- **35 questions is small.** Enough to show that retrieval matters (the lift is significant), not enough to rank strategies. Most questions are single-fact lookups.
- **The judge is an LLM from the same family as the generator** (`gpt-4o-mini`). The tooling to measure agreement with a human (`evals/judge_validation.py`, Cohen's kappa) exists, but the 35 human labels are not filled in yet, so the judge is not validated.
- **Only 4 unanswerable questions**, so "declined 4 of 4" is not a hallucination rate.
- **CI does not re-ask the model** (see above). The live gate needs a key and is manual.
- **Gold-page citation accuracy is a strict lower bound** (61.3%, 19 of 31): facts repeat across a filing, so a correct citation can miss the curated gold list. "Cites only pages it was shown" is the check that needs no curation.
- **Some numbers in the evaluation report have no committed run file yet**: the IBM Granite 3.3 8B comparison, the prompt-injection probes (3 of 3) and the two-run determinism check. Their run outputs are gitignored.
- **The demo shows stored answers only.** It cannot take a new question; that needs the API and a key.

## Layout

```
src/docintel/          ingest, chunk, embed, store, retrievers, generate, pipeline (CLI),
                       service, api (FastAPI), tracing, web/ (chat UI), sources/ (SEC EDGAR)
evals/                 harness, run_eval, sweep, chunk_sweep, judge, stats, offline_gate,
                       bm25_check, regression_gate, robustness, judge_validation, report_html
evals/results/         committed run (latest.json), leaderboards, offline_check, bm25_offline
site/                  static demo page; scripts/build_demo.py writes its data.json
docs/technical_notes/  evaluation report and methods
data/raw/              source documents (gitignored; bm25_check.py --fetch downloads them)
tests/                 unit tests (no network, no key)
.github/workflows/     eval-gate (CI), live-eval (manual, paid), pages (demo)
```

[`LEARN.md`](LEARN.md) is a short architecture guide and [`ROADMAP.md`](ROADMAP.md) lists what is next. Source documents, vector stores and secrets stay out of git.
