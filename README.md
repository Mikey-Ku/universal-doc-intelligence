# Universal Document Intelligence Platform

A configurable **RAG + reasoning** system for asking grounded questions over long
documents. It ingests PDFs, chunks source text, embeds chunks, stores them in a local
vector database, retrieves relevant passages, and generates cited answers from the
retrieved context.

The project is designed around measurable quality: retrieval behavior, answer grounding,
latency, and cost should be evaluated before claims are made.

New here? Read [`LEARN.md`](./LEARN.md) for a compact architecture guide. There is also a
click-through [CodeTour](./.tours/onboarding.tour) for the pipeline.

## Status

Working CLI product:

- PDF ingestion with page metadata
- token-aware chunking with overlap
- OpenAI embeddings
- Chroma persistent vector storage
- dense vector retrieval
- Claude answer generation with inline page citations
- unit tests and lint checks

See [`ROADMAP.md`](./ROADMAP.md) for the capability plan and evaluation targets.

## Stack

| Layer | Choice |
|---|---|
| Language / packaging | Python 3.11+ · `uv` |
| Generation | Anthropic Claude via API |
| Embeddings | OpenAI `text-embedding-3-large` |
| Vector store | Chroma |
| Configuration | `pydantic-settings` + `.env` |
| Logging | `structlog` |
| Testing / linting | `pytest` · `ruff` |

## Quickstart

```bash
# 1. install deps (uv)
uv sync --extra dev

# 2. set keys
cp .env.example .env   # then fill in ANTHROPIC_API_KEY and OPENAI_API_KEY

# 3. add a source PDF
# save it under data/raw/, for example data/raw/apple-10k.pdf

# 4. build the local vector index
uv run python -m docintel.pipeline --index data/raw/apple-10k.pdf

# 5. ask a question
uv run python -m docintel.pipeline "What were Apple's total net sales in fiscal 2023?"
```

## Quality Checks

Current local verification: **13 passing tests**, Ruff clean, and source/test compilation
clean.

```bash
uv run pytest
uv run ruff check .
uv run python -m compileall src tests
```

## Public Source Collection

The project includes a first connector for official SEC EDGAR filings, useful for
competitor-analysis corpora across public companies.

```bash
uv run python -m docintel.sources.sec AAPL MSFT GOOGL AMZN NVDA \
  --forms 10-K 10-Q 8-K \
  --limit 2 \
  --manifest data/manifests/sec_ai_competitors.jsonl \
  --user-agent "Your Name your-email@example.com"
```

Add `--download` to save primary filing documents into ignored `data/raw/sec/`.

## Layout

```
src/docintel/     pipeline modules: ingest → chunk → embed → store → retrieve → generate
docs/technical_notes/  technical notes and decision records
data/raw/         source documents (gitignored)
data/manifests/   public source metadata manifests
tests/            unit tests
```

## Evaluation Targets

The next major product capability is a reproducible evaluation harness:

- fixed question set with expected answers and source pages
- retrieval accuracy / recall at `k`
- grounded-answer checks against retrieved context
- vanilla-LLM baseline for comparison
- latency and API cost tracking per query
