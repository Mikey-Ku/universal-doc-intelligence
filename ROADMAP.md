# Roadmap — Universal Document Intelligence Platform

> Canonical source of truth (the Notion Roadmap page mirrors this). 12 weeks, ~150h.

## Phases

- [ ] **Weeks 1–2 — Foundation + naive pipeline** *(current)*
  - End-to-end naive RAG on Apple's 10-K: ingest → chunk → embed → store (Chroma) → retrieve → generate (Claude) → answer with citations.
  - First learning-log entries: tokenization, embeddings, chunking *(Michael drafts)*.
- [ ] **Weeks 3–4 — Retrieval quality**
  - Hybrid search (dense + `rank_bm25`), Cohere reranking, query rewriting, inline citations.
- [ ] **Weeks 5–6 — Evaluation framework**
  - Eval harness + finance eval set *(Michael writes every question)* + vanilla-LLM baselines. Metrics: faithfulness, answer relevance, context precision/recall, cost, latency.
- [ ] **Weeks 7–8 — Domain pluggability**
  - Refactor to domain-configurable; add legal + healthcare eval sets.
- [ ] **Weeks 9–10 — Production polish**
  - Streamlit UI, LangSmith observability, Docker, deploy (Railway/Fly.io), local-model baseline.
- [ ] **Weeks 11–12 — Ship**
  - Blog post *(Michael first draft)*, demo video, README polish, public release.

## Cut-scope triggers

- Behind by week 6 → cut a domain (drop to two), **never** cut eval rigor.
- v1 explicitly excludes: agents, fine-tuning, graph-RAG.

## Component inventory (build order)

1. `ingest` — PDF → clean text (+ page/section metadata)
2. `chunk` — text → chunks **(Michael's decision: strategy, size, overlap)**
3. `embed` — chunks → vectors (OpenAI `text-embedding-3-large`)
4. `store` — vectors → Chroma collection
5. `retrieve` — query → top-k chunks
6. `generate` — chunks + query → grounded answer with citations (Claude Sonnet 4.6)
7. `pipeline` — wires 1–6 into one CLI entry point
8. `evals/` — harness + question sets + baselines *(weeks 5+)*
