# Universal Document Intelligence Platform

A configurable **RAG** system for asking grounded, page-cited questions over long
documents, built **evaluation-first**: retrieval quality, answer grounding, latency,
and cost are measured before any claim is made.

It ingests PDFs or HTML, chunks and embeds the text, stores it in a local vector
database, retrieves relevant passages (dense · BM25 · hybrid · rerank), and generates
answers grounded in the retrieved context with inline page citations. A full evaluation
harness measures the system across a multi-document corpus and compares retrieval
strategies in an ablation.

New here? Read [`LEARN.md`](./LEARN.md) for a compact architecture guide, and
[`docs/technical_notes/evaluation-report.md`](./docs/technical_notes/evaluation-report.md)
for the measured results.

## What works today

- **Ingestion**: PDF (native pages) and HTML (SEC `.htm`, synthetic pages)
- **Chunking**: token windows with configurable size / overlap
- **Retrieval strategies**: dense, BM25, hybrid (Reciprocal Rank Fusion), optional rerank
- **Generation**: OpenAI answers with inline `[p.N]` citations, grounded to context
- **Evaluation harness**: multi-document corpus, retrieval IR metrics (recall@k, MRR,
  nDCG), answer accuracy vs a no-retrieval baseline, citation accuracy, faithfulness,
  hallucination rate, latency, and measured cost
- **Ablation engine**: sweep retrieval strategies and chunk sizes; leaderboards + HTML report
- **Service**: FastAPI `/query` `/index` `/collections` + a chat UI with cited-page
  highlighting and a live span trace
- **Observability**: lightweight span tracing on the query path
- **Rigor**: bootstrap 95% CIs + paired significance tests, temperature 0,
  git+data run provenance, a **CI regression gate** (fails the build on quality drops),
  judge-validation tooling (Cohen's κ; the human labels are not collected yet), and
  prompt-injection robustness probes
- **Tests + lint**: 64 passing tests, Ruff clean

### Measured headline (see the report for full detail)

Four-document corpus: Apple 10-K, the RAG paper, the Bitcoin whitepaper, and a
**live SEC EDGAR filing** (GitLab's FY2026 10-K, fetched by the collector and
ingested as HTML). Under hybrid retrieval: **94.3% answer accuracy** vs a 38.6%
no-retrieval baseline (**+55.7 pts**), 0.97 faithfulness, all 4 unanswerable
questions declined, and **every cited page is one the model was actually shown**,
at ~$0.0004/query. These come from `evals/results/latest.json` (commit `f52478f`),
the run the CI gate reads.

Reported honestly: at N=35 the +7.1pt gain of hybrid over dense is **not
statistically significant** (p≈0.19), so the question set has to grow before that
gap can be claimed. Seed question sets, not a published benchmark; see the
report's limitations.

## Stack

| Layer | Choice |
|---|---|
| Language / packaging | Python 3.11+ · `uv` |
| Generation / embeddings | OpenAI (`gpt-4o-mini`, `text-embedding-3-large`) |
| Retrieval | Chroma (dense) + `rank_bm25` (sparse) + RRF |
| Service | FastAPI · Uvicorn |
| Config / logging | `pydantic-settings` · `structlog` |
| Testing / linting | `pytest` · `ruff` |

## Quickstart

```bash
uv sync --extra dev
cp .env.example .env            # add OPENAI_API_KEY (+ SEC_USER_AGENT for the collector)

# index a document (PDF or HTML) and ask a question
uv run python -m docintel.pipeline --index data/raw/apple-10k.pdf
uv run python -m docintel.pipeline "What were Apple's total net sales in fiscal 2023?"
```

### Evaluate

```bash
uv run python evals/run_eval.py --strategy hybrid --faithfulness   # one config, full corpus
uv run python evals/sweep.py                                       # retrieval-strategy ablation
uv run python evals/chunk_sweep.py                                 # chunk-size ablation
uv run python evals/report_html.py                                 # render results/report.html
```

### Rigor checks

```bash
uv run python evals/regression_gate.py     # fail if metrics drop below thresholds.json (CI gate)
uv run python evals/robustness.py          # prompt-injection + determinism probes
uv run python evals/judge_validation.py --template   # then fill human_labels.jsonl → Cohen's κ
```

### Serve (API + chat UI)

```bash
uv run uvicorn docintel.api:app --reload    # then open http://127.0.0.1:8000
```

## Quality checks

```bash
uv run pytest
uv run ruff check .
```

## Public source collection (SEC EDGAR)

```bash
uv run python -m docintel.sources.sec --trial-set focused-b2b --limit 2 \
  --user-agent "Your Name your-email@example.com" --download
```

Downloaded filings (`.htm`) are now ingestible directly via `--index`. See
`--list-trial-sets` for the reproducible cohorts.

## Layout

```
src/docintel/     ingest · chunk · embed · store · retrieve(rs) · generate · pipeline
                  service · api · web/ · tracing · sources/
evals/            harness · run_eval · sweep · chunk_sweep · judge · report_html · corpus + dataset
docs/technical_notes/   methodology + measured evaluation report
data/raw/         source documents (gitignored)   ·   data/manifests/  SEC metadata
tests/            unit tests
```

## Scope

RAG, not fine-tuning. No agents or graph-RAG in v1. Accuracy claims are backed by the
eval harness before publication; source documents, vector stores, and secrets stay out
of git.
