# Universal Document Intelligence Platform

A configurable **RAG + reasoning** system, proven across three industries (finance,
legal, healthcare), built around a **rigorous evaluation framework** — not a demo.

The differentiator vs. typical portfolio RAG projects: **honest measurement against
vanilla-LLM baselines**, plus a domain-pluggability story. Quality is *measured*, not asserted.

> Flagship project of Michael Ku's Summer 2026 AI portfolio. 12 weeks, ~150 hours.
> Working notes & decisions live in Notion; this repo is the artifact.

## Status

**Week 1 of 12** — building the end-to-end *naive* pipeline on Apple's 10-K.
See [`ROADMAP.md`](./ROADMAP.md) for the full plan and `../../STATE.md` for the live session log.

## Stack (locked)

| Layer | Choice |
|---|---|
| Language / packaging | Python 3.11+ · `uv` |
| Generation | Claude Sonnet 4.6 (Anthropic API) |
| Embeddings | OpenAI `text-embedding-3-large` |
| Vector store | Chroma (dev) → Qdrant (prod) |
| Sparse retrieval | `rank_bm25` (added week 3) |
| Reranking | Cohere Rerank (added week 3) |
| Backend / UI | FastAPI · Streamlit |
| Observability | LangSmith · `structlog` |
| Deploy | Docker · Railway / Fly.io |

## Quickstart

```bash
# 1. install deps (uv)
uv sync

# 2. set keys
cp .env.example .env   # then fill in ANTHROPIC_API_KEY and OPENAI_API_KEY

# 3. drop the Apple 10-K PDF into data/raw/ (see data/raw/README.md)

# 4. run the naive pipeline end-to-end
uv run python -m docintel.pipeline "What were Apple's total net sales in fiscal 2023?"
```

## Layout

```
src/docintel/     pipeline modules: ingest → chunk → embed → store → retrieve → generate
evals/            eval sets + harness (Michael writes the questions)
docs/learning_log/  concept write-ups exported from Notion at each phase milestone
data/raw/         source documents (gitignored)
tests/            unit tests
```

## Hard rules (do not break)

1. Michael writes **every eval question**.
2. Michael writes the **first draft of every project-decision concept** (e.g. chunking strategy).
3. Michael writes the **blog-post first draft**.
4. **No agents, no fine-tuning, no graph-RAG in v1.**
5. If behind by week 6, **cut a domain — never cut eval rigor.**
