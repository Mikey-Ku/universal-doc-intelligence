# Product Plan — Universal Document Intelligence Platform

This file tracks product capabilities, not a time-based schedule.

## Implemented

- [x] PDF ingestion with page-level metadata
- [x] token-window chunking with configurable chunk size and overlap
- [x] OpenAI embedding client
- [x] persistent Chroma vector store
- [x] dense vector retrieval
- [x] Anthropic generation with context-only citation prompt
- [x] CLI entry point for indexing and question answering
- [x] unit tests for chunking behavior

## Next Product Capabilities

- [ ] reproducible eval dataset with expected answers and source pages
- [ ] evaluation harness for retrieval accuracy, answer grounding, latency, and API cost
- [ ] no-document / vanilla-LLM baseline comparison
- [ ] improved chunking strategy based on eval results
- [ ] hybrid retrieval with dense vectors plus sparse keyword matching
- [ ] optional reranking stage for retrieved candidates
- [ ] small UI or API wrapper for demos
- [ ] example report with measured results

## Component Inventory

1. `ingest` — PDF → clean text with page metadata
2. `chunk` — text → overlapping token chunks
3. `embed` — chunks → vectors (OpenAI `text-embedding-3-large`)
4. `store` — vectors → Chroma collection
5. `retrieve` — query → top-k chunks
6. `generate` — chunks + query → grounded answer with citations
7. `pipeline` — wires 1–6 into one CLI entry point
8. `evals/` — planned harness, question sets, and baselines

## Scope Boundaries

- The current system is RAG, not fine-tuning.
- Claims about accuracy should be backed by the eval harness before being published.
- Source documents, vector stores, and secrets stay out of git.
