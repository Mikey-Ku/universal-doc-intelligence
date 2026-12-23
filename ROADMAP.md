# Product Plan — Universal Document Intelligence Platform

This file tracks product capabilities, not a time-based schedule.

## Implemented

- [x] PDF ingestion with page-level metadata
- [x] token-window chunking with configurable chunk size and overlap
- [x] OpenAI embedding client
- [x] persistent Chroma vector store
- [x] dense vector retrieval
- [x] OpenAI generation with context-only citation prompt
- [x] CLI entry point for indexing and question answering
- [x] unit tests for chunking behavior
- [x] reproducible eval dataset with verified expected answers and source pages
- [x] evaluation harness for retrieval accuracy, answer grounding, latency, and API cost
- [x] no-document / vanilla-LLM baseline comparison
- [x] example report with measured results (`evals/results/latest.json`, `docs/technical_notes/evaluation-report.md`)
- [x] multi-document corpus with per-document isolated collections + breakdown
- [x] standalone HTML evaluation report (`evals/report_html.py`)
- [x] technical evaluation write-up (`docs/technical_notes/evaluation-report.md`)
- [x] pluggable retrieval strategies — dense, BM25, hybrid (RRF), rerank (`retrievers.py`)
- [x] hybrid retrieval: retrieval hit rate 77.4→87.1%, answer score 87.1→94.3% vs dense (sweep `20260724T230232Z`; not significant at 35 questions, p = 0.193)
- [x] reranking stage (LLM/Cohere cross-encoder) — improves ranking precision
- [x] ablation sweep + leaderboard (`evals/sweep.py`) — eval as a decision engine
- [x] richer eval metrics — recall@k, MRR, nDCG, citation accuracy, faithfulness, hallucination rate
- [x] judge hardening — configurable model, ensemble/majority vote (`judge_ensemble`)
- [x] FastAPI service + chat UI with cited-chunk view and span trace (`api.py`, `service.py`, `web/`)
- [x] lightweight span tracing for the query path (`tracing.py`)
- [x] chunk-size ablation (`evals/chunk_sweep.py`) — evidence for the chunking decision
- [x] HTML ingestion so SEC EDGAR `.htm` filings are usable end-to-end (`ingest.load_document`)
- [x] section anchoring for unpaginated HTML — each synthetic page carries the
      `Item` heading it falls under, surfaced with every retrieved passage
- [x] collections record what they hold (`store.describe`), so the query UI offers
      documents by title and hides indexes built only for the chunk-size sweep
- [x] live SEC filing in the corpus — GitLab FY2026 10-K fetched by the collector, HTML-ingested, evaluated
- [x] service-layer tests (FastAPI TestClient, service, tracing)

### Rigor package
- [x] statistical honesty — bootstrap 95% CIs on metrics + paired significance test (`evals/stats.py`)
- [x] temperature 0 for generation + judging (retrieval is deterministic; hosted generation still varies in wording between runs)
- [x] reproducibility — every run stamped with git SHA + dataset/corpus hashes (`provenance`)
- [x] CI quality gate — `evals/regression_gate.py` + `thresholds.json` + GitHub Actions (`.github/workflows/eval-gate.yml`)
- [x] judge validation tooling — Cohen's κ vs human labels (`evals/judge_validation.py`)
- [x] adversarial robustness — prompt-injection + determinism probes (`evals/robustness.py`)
- [x] 64 unit tests, Ruff clean

## Next Product Capabilities

- [ ] fill the judge κ labels (owner: Michael) — template ready at `evals/human_labels.template.jsonl`
- [ ] chunking decision, informed by the chunk sweep (owner: Michael)
- [ ] expand each document's eval question set to the full published size (owner: Michael)
- [ ] surface the section anchor in the cited answer itself, not only in the
      retrieved passages, so an HTML citation reads "Item 7" rather than a
      synthetic page number
- [ ] export traces to a real backend (Phoenix / OpenTelemetry)

## Component Inventory

1. `ingest` — PDF → clean text with page metadata
2. `chunk` — text → overlapping token chunks
3. `embed` — chunks → vectors (OpenAI `text-embedding-3-large`)
4. `store` — vectors → Chroma collection
5. `retrieve` / `retrievers` — query → top-k chunks (dense · BM25 · hybrid · rerank)
6. `generate` — chunks + query → grounded answer with citations
7. `pipeline` — wires 1–6 into one CLI entry point
8. `service` + `api` + `web` — traced query service, FastAPI, and chat UI
9. `tracing` — span-based observability for the query path
10. `evals/` — harness, config-driven runner, ablation sweep, judge, HTML report

## Scope Boundaries

- The current system is RAG, not fine-tuning.
- Claims about accuracy should be backed by the eval harness before being published.
- Source documents, vector stores, and secrets stay out of git.
