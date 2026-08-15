# Evaluation Report — Multi-Document RAG, with Ablation

*Technical methodology + measured results. Every number here comes from a run of
the harness in `evals/`; nothing is asserted. A public-facing blog write-up in
Michael's voice is a separate deliverable — this note is the factual source it
draws from.*

Models: generation `gpt-4o-mini` · embedding `text-embedding-3-large` · judge
`gpt-4o-mini` · top-k 5.

## 1. Why evaluate this way

A RAG system fails at two independent stages: **retrieval** (did the right
context reach the model?) and **generation** (given the context, did it answer
correctly and stay grounded?). A single accuracy number hides which stage broke.
So the harness measures them separately, runs every question through a
**no-retrieval baseline** (the same model answering from memory) to make the
*lift* from retrieval explicit, and — new in this iteration — **sweeps retrieval
strategies** so improvements are chosen by measurement, not intuition.

Metrics per question: retrieval **hit rate, recall@k, precision@k, MRR, nDCG@k**;
answer **accuracy** (LLM-judge, RAG vs baseline); **citation accuracy** (does the
cited page contain the answer?); **faithfulness** (is every claim supported by
retrieved context?); **hallucination rate** on unanswerable questions; **latency**
and **cost** from measured token usage.

## 2. Corpus design

Four documents chosen to differ on every axis, each indexed into its **own
isolated vector collection**:

| Document | Type | Pages | Content profile |
|---|---|---|---|
| Apple FY2023 10-K | SEC filing (PDF) | 80 | dense numeric tables, MD&A prose |
| Lewis et al. 2020 (RAG paper) | academic ML paper (PDF) | 19 | conceptual prose, equations |
| Bitcoin whitepaper (Nakamoto 2008) | protocol whitepaper (PDF) | 9 | short, definitional |
| GitLab FY2026 10-K | **live SEC filing (HTML/iXBRL)** | 148* | real EDGAR filing, fetched by the collector |

35 verified questions (answers + gold pages checked against the extracted text),
including 4 unanswerable grounding probes. \*The GitLab filing is an unpaginated
inline-XBRL `.htm` pulled live from SEC EDGAR by `docintel.sources.sec` and split
into synthetic pages — it exercises the full collector → HTML-ingest → eval path
on a real document.

## 3. The ablation — making it better, measured

Same corpus, same questions; only the retrieval strategy changes. Each rung adds
one idea on top of the last.

| Config | Retr hit% | Recall@k | MRR | nDCG@k | RAG acc% | Cite% | Latency |
|---|---|---|---|---|---|---|---|
| dense (original) | 77.4 | 0.723 | 0.653 | 0.672 | 88.6 | 67.7 | 1.65s |
| bm25 | 64.5 | 0.508 | 0.462 | 0.501 | 85.7 | 41.9 | 1.19s |
| **hybrid (RRF)** | 87.1 | 0.790 | 0.647 | 0.687 | 94.3 | 61.3 | **1.32s** |
| **hybrid + rerank** | **90.3** | **0.855** | **0.760** | **0.773** | **95.7** | **80.6** | 2.72s |

Per-document RAG accuracy across configs:

| Config | apple-10k | rag-paper | bitcoin | gitlab-10k |
|---|---|---|---|---|
| dense | 90.9 | 62.5 | 100.0 | 100.0 |
| bm25 | 90.9 | 81.2 | 93.8 | 75.0 |
| hybrid | 100.0 | 87.5 | 93.8 | 93.8 |
| **hybrid+rerank** | **100.0** | **87.5** | 93.8 | **100.0** |

*(On the earlier 3-PDF corpus, hybrid alone was the winner and rerank slightly
hurt. Adding the harder live HTML filing flipped that — see below. This is why the
ablation is a standing tool, not a one-time result.)*

### What the ablation says

- **Both hybrid variants crush dense and BM25 alone.** BM25 alone is a trap —
  best latency but it collapses on retrieval hit (64.5%) and citation (41.9%)
  because it only catches exact-term questions. Dense alone misses the short
  needles ("21M documents", "MIPS") buried in prose. Fusing them with **Reciprocal
  Rank Fusion** (which combines *ranks*, so cosine and BM25 scores never need
  normalising) gets the wins of both.
- **Reranking now earns its cost — because the corpus got harder.** On the 3-PDF
  corpus rerank was a slight net negative; adding the messy live HTML filing
  flipped it: rerank takes answer accuracy 94.3→**95.7%**, ranking MRR 0.65→0.76,
  and — most striking — **citation accuracy 61→81%**, largely by cleaning up the
  GitLab HTML doc (93.8→100%). The cost is latency roughly doubling (1.3→2.7s).
- **The honest recommendation is a choice, not a single winner:** **hybrid** is the
  cost-effective default (94.3% at 1.3s); **hybrid+rerank** is the quality-max
  option (95.7% at 2.7s) and the one to use when citation precision matters or the
  documents are messy.

### Chunk size — a real trade-off, not a winner

Holding retrieval at hybrid and varying chunk size (evidence for the chunking
decision, which is an owner call):

| Chunking | Retr hit% | Recall@k | nDCG@k | RAG acc% | Cite% | Latency |
|---|---|---|---|---|---|---|
| 256 / 32 | 91.7 | 0.875 | 0.689 | 94.4 | 66.7 | 1.29s |
| 512 / 64 | 91.7 | 0.833 | 0.713 | 92.6 | **79.2** | 1.38s |
| 1024 / 128 | 91.7 | 0.833 | **0.754** | **96.3** | 66.7 | 1.45s |

Retrieval hit rate is **flat** across chunk sizes — hybrid finds the right page
regardless. The trade-off is downstream: **larger chunks (1024) give the best
answer accuracy** (more context per hit; the prose-heavy RAG paper climbs to
93.8%), while **smaller/medium chunks (512) give the best citation precision**
(a chunk maps to one page more cleanly; 1024-token chunks span more and cite less
precisely). There is no dominant setting — the right choice depends on whether
answer accuracy or citation precision matters more for the use case.

## 4. Baseline comparison — where retrieval actually earns its keep

Under the winning hybrid config, corpus answer accuracy is **95.7%** vs a
no-retrieval baseline of **42.9%** (**+52.8 pts**), faithfulness **0.971**,
hallucination rate **0%**. The lift is wildly uneven by document, and that
unevenness is the real insight:

- **Apple 10-K**: baseline ~18% — the model does not have FY2023 figures in its
  weights — so retrieval is doing essentially all the work.
- **RAG paper / Bitcoin whitepaper**: baseline 50–69% — famous documents the model
  partly memorised in pretraining, so retrieval adds less.
- **GitLab FY2026 10-K**: RAG **93.8%** vs baseline ~44% — a *recent* filing whose
  specific figures ($955.2M revenue, 2,580 team members) the model cannot have
  memorised, so retrieval does the work. This is the clearest real-world case.

**Retrieval's value concentrates on private, specific, or recent data** — exactly
the enterprise use case — and is smaller for well-known public text.

### Correction: the low HTML "citation accuracy" was a broken metric

An earlier version of this report claimed citation accuracy on the GitLab filing
was poor (~29% vs ~75% on PDFs) and blamed unpaginated HTML. **That conclusion was
wrong, and the way it was found is worth recording.**

Investigating the six "misses" showed the gold page had usually *been retrieved*
and the answer was correct — the model had simply cited a different retrieved
page. Checking each cited page against the source document found that **all six
genuinely contain the fact**. Example: total revenue ($955,224K) appears in both
the Business overview (block 10) and MD&A (blocks 93–94); the gold list named
only the MD&A blocks, so a correct citation scored as a miss.

The metric was measuring **gold-set coverage, not citation fidelity**. In a
148-block filing, facts repeat across sections, so a hand-listed gold page is a
poor oracle.

The fix was to correct the *measurement*, not to widen the gold lists — quietly
broadening gold data until a number improves is how metrics stop meaning
anything. Two citation metrics are now reported separately:

- **`citation_accuracy_pct`** (gold-based): kept, but documented as a strict
  **lower bound** — a citation can be correct yet not match the curated list.
- **`citation_supported_pct`** (new): is every cited page one the model was
  actually shown? This catches *fabricated* page numbers, needs no gold curation,
  and is the safety-relevant property.

**Section anchors** were also added while investigating this (`Item 1A. RISK
FACTORS` etc., detected from the text stream since filings use styled spans, not
heading tags). They make provenance human-meaningful in the API and UI and give
the generator section context — but, measured honestly, they did **not** move
answer accuracy or the citation metric. They are justified as provenance, not as
a fix to a metric that turned out not to be broken in the first place.

## 5. Grounding held

All three unanswerable probes were correctly declined under hybrid (hallucination
rate **0%**). The sharpest case: asked to confirm Bitcoin's "21 million maximum
supply" (a real fact, *not stated in the whitepaper*), the RAG system declined
while the no-context baseline confidently asserted it — retrieval actively
*suppressed* a plausible hallucination. Faithfulness (answer ⊆ retrieved context)
averaged **0.981** across the corpus.

## 6. The system now

The pipeline grew from a CLI into a small service, all measured by the same harness:

- **Pluggable retrieval** (`retrievers.py`): `dense` · `bm25` · `hybrid` (RRF) ·
  `rerank` (LLM or Cohere cross-encoder), behind one interface.
- **Ablation engine** (`evals/sweep.py`): runs any set of configs and emits a
  leaderboard; baseline + index are cached across configs so extra rungs are cheap.
- **Richer metrics + judge hardening** (`evals/harness.py`, `judge.py`): IR
  metrics, citation accuracy, faithfulness, hallucination rate; configurable and
  ensemble/majority-vote judging.
- **Service + UI + tracing** (`api.py`, `service.py`, `web/`, `tracing.py`):
  FastAPI `/query` returns answer + citations + retrieved chunks + latency + cost
  + a nested span trace; a chat UI renders all of it and highlights cited pages.
- **HTML ingestion** (`ingest.load_document`): PDFs keep native page numbers; HTML
  (SEC EDGAR `.htm`) is extracted and split into synthetic pages, so the SEC
  collector's filings are now usable end-to-end. HTML citations point to a text
  block, not a printed page — an honest limitation of unpaginated sources.

## 6b. How the numbers are kept honest (rigor)

Measuring is only half of it; the numbers also have to be *trustworthy*.

- **Statistical honesty.** Every accuracy is reported with a bootstrap 95% CI, and
  configs are compared with a **paired bootstrap significance test** (`evals/stats.py`).
  At N≈35 a 2-point gap is often not significant — the sweep now says so explicitly
  rather than implying a winner that's within noise.
- **Determinism.** Generation and judging run at **temperature 0**; the same query
  returns the same answer across repeated runs (verified). Non-reproducible evals
  aren't evals.
- **Reproducibility / provenance.** Each run is stamped with the **git SHA** and
  **dataset/corpus content hashes**, so any number can be traced to exact code + data.
- **Regression gate.** `evals/regression_gate.py` checks results against
  `thresholds.json` (accuracy, faithfulness, hallucination, latency, cost) and exits
  non-zero on a breach; a GitHub Actions workflow runs it on every push/PR, so a
  quality regression **cannot merge**.
- **Adversarial robustness.** `evals/robustness.py` injects "ignore your instructions"
  text into retrieved passages and confirms the system treats context as data, not
  commands (**3/3 probes resisted**).
- **Judge validation.** `evals/judge_validation.py` scores the LLM judge against a
  human-labelled subset (Cohen's κ) with a confusion matrix — the grader itself is
  audited, not trusted blindly.

## 7. Limitations (stated plainly)

- **Small seed sets** (8–11 Qs/doc) — enough to drive strategy decisions, not a
  published benchmark. Headline numbers for public copy need the full
  owner-authored question set through this same harness.
- **Judge = generator family** (`gpt-4o-mini`). `judge_ensemble` supports a
  cross-model panel and `judge_validation.py` measures Cohen's κ against human
  labels — but the human labels still need to be written (template is generated).
- **Gold-page coverage**: `citation_accuracy_pct` is a strict lower bound — facts
  repeat across pages, so correct citations can miss a curated gold list (see the
  correction in §4). `citation_supported_pct` is the curation-free companion.
  Broadening the gold lists is an owner decision, deliberately not done here to
  avoid moving a metric by editing its answer key.
- **Section anchors are heuristic**: derived from "Item N." markers in the text,
  with a density filter for the table of contents. They work well on 10-K filings
  and on ordinary HTML with real heading tags; other document families would need
  their own patterns.
- **Chunking is fixed** at 512/64 page-split windows; the chunk sweep provides the
  evidence but the choice is Michael's.

## 8. Swapping the generator: IBM Granite 3.3 8B vs gpt-4o-mini

Run 2026-08-15. The generation provider is now a setting rather than a hard-wired
client, so an open-weight model served locally by Ollama goes through this harness
with nothing else changed. Retrieval, chunking, prompt, temperature and the judge
are identical on both sides, and the judge stays on `gpt-4o-mini` regardless of
which model is being graded. Same `dataset_sha` (`6301e3f2dcee`) and `corpus_sha`
(`74d172c6f2e7`) on both runs, so only the generator moved.

| metric | granite3.3:8b (local) | gpt-4o-mini | delta |
|---|---|---|---|
| answer accuracy | 92.9% [85.7, 98.6] | 94.3% | -1.4 |
| no-retrieval baseline | 30.0% | 38.6% | -8.6 |
| **retrieval lift** | **+62.9 pts** | +55.7 pts | **+7.2** |
| retrieval hit rate | 87.1% | 87.1% | 0 |
| citations pointing to a page actually shown | 95.0% | 100% | -5 |
| citation accuracy vs gold key | 45.2% | 61.3% | -16.1 |
| hallucination on unanswerable probes | 0.0% | 0.0% | 0 |
| faithfulness | 1.00 | 0.971 | +0.03 |
| avg latency | 9.35 s | 1.26 s | +8.1 |

**The accuracy difference is not claimable.** 1.4 points sits inside this
harness's own run-to-run variation: the identical gpt-4o-mini configuration has
produced 94.3% and 95.7% on different runs, with no-retrieval baselines of 38.6%,
40.0% and 42.9% on byte-identical data. The confidence intervals overlap heavily.
The honest reading is that a local 8B open-weight model answered this corpus about
as well as the hosted model, not that it lost.

**The difference that is real is citation.** 95.0% of Granite's citations pointed
to a page it was actually shown, against 100% for gpt-4o-mini. That 5% is the
failure mode this metric exists to catch, because it needs no answer key and it
detects fabrication rather than disagreement with a gold list. It is the number
that would decide the choice in a deployment, not the accuracy figure.

**Retrieval mattered more to the smaller model.** Granite's no-retrieval baseline
was 8.6 points worse, so the same retrieval bought it 62.9 points against 55.7.
A model that knows less from memory gains more from being handed the document,
which is an argument for the retrieval pipeline rather than against the model.

**Two caveats.** Latency compares a laptop to a hosted API and is not an
infrastructure comparison. Cost is not reported: `_cost()` returns 0.0 for models
absent from `PRICING`, so the near-zero figure for Granite is an artifact of the
price table, not a measured saving.

**Run-to-run variance is now a known property of this harness**, and it was found
while setting this comparison up. Determinism was previously verified at the level
of a single question repeated three times. Across the full 35-question set the
aggregate moves by a few points between runs on identical inputs, which is the
number any future comparison has to clear before it means anything.

## 9. Reproduce

```bash
uv run python evals/run_eval.py --strategy hybrid --faithfulness   # single config

# same harness against a local open-weight model (needs `ollama serve`)
GENERATION_PROVIDER=ollama GENERATION_MODEL=granite3.3:8b \
  uv run python evals/run_eval.py --strategy hybrid --faithfulness
uv run python evals/sweep.py                                        # ablation ladder
uv run python evals/report_html.py                                 # HTML report
uv run uvicorn docintel.api:app --reload                           # service + UI
```

Outputs land in `evals/results/`: `run-<stamp>.json`, `latest.md`,
`leaderboard.md`, `report.html`.
