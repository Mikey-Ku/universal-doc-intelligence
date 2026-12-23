# Evaluation Report: Multi-Document RAG, with Ablation

*Technical methodology + measured results. Every number here comes from a run of
the harness in `evals/`; nothing is asserted. A public-facing blog write-up in
Michael's voice is a separate deliverable; this note is the factual source it
draws from.*

Models: generation `gpt-4o-mini` · embedding `text-embedding-3-large` · judge
`gpt-4o-mini` · top-k 5.

## 1. Why evaluate this way

A RAG system fails at two independent stages: **retrieval** (did the right
context reach the model?) and **generation** (given the context, did it answer
correctly and stay grounded?). A single accuracy number hides which stage broke.
So the harness measures them separately, runs every question through a
**no-retrieval baseline** (the same model answering from memory) to make the
*lift* from retrieval explicit, and **sweeps retrieval strategies** so
improvements are chosen by measurement, not intuition.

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
into synthetic pages. It exercises the full collector → HTML-ingest → eval path
on a real document.

## 3. The ablation: making it better, measured

Same corpus, same questions; only the retrieval strategy changes. Each rung adds
one idea on top of the last. Numbers are from sweep `20260724T230232Z`, the one in
`evals/results/leaderboard.md`. (An earlier version of this table quoted a
previous sweep, which is why it disagreed with the leaderboard.)

| Config | Retr hit% | Recall@k | MRR | nDCG@k | RAG acc% | Cite% | Latency |
|---|---|---|---|---|---|---|---|
| dense (original) | 77.4 | 0.723 | 0.653 | 0.672 | 87.1 | 64.5 | 1.23s |
| bm25 | 64.5 | 0.508 | 0.462 | 0.501 | 87.1 | 45.2 | 0.92s |
| **hybrid (RRF)** | 87.1 | 0.790 | 0.647 | 0.687 | **94.3** | 61.3 | 1.24s |
| **hybrid + rerank** | **93.5** | **0.855** | **0.776** | **0.795** | **94.3** | **83.9** | 2.34s |

Per-document RAG accuracy across configs:

| Config | apple-10k | rag-paper | bitcoin | gitlab-10k |
|---|---|---|---|---|
| dense | 90.9 | 62.5 | 93.8 | 100.0 |
| bm25 | 90.9 | 87.5 | 93.8 | 75.0 |
| hybrid | 100.0 | 87.5 | 93.8 | 93.8 |
| hybrid+rerank | 100.0 | 81.2 | 93.8 | 100.0 |

None of the answer-accuracy differences in this table is statistically
significant at 35 questions: hybrid against dense is +7.1 points with p = 0.19,
and hybrid + rerank against dense is also +7.1 with p = 0.17 (paired bootstrap).
The retrieval-level differences are larger and more consistent than the
answer-level ones.

### What the ablation says

- **Both hybrid variants retrieve better than dense or BM25 alone.** BM25 alone
  has the best latency but the worst retrieval hit rate (64.5%) and citation
  accuracy (45.2%), because it only catches exact-term questions. Dense alone
  misses the short needles ("21M documents", "MIPS") buried in prose. Fusing them with **Reciprocal
  Rank Fusion** (which combines *ranks*, so cosine and BM25 scores never need
  normalising) gets the wins of both.
- **Reranking ties on answer accuracy and buys better sources.** Hybrid + rerank
  scores the same 94.3% as hybrid, but raises retrieval hit rate from 87.1% to
  93.5%, MRR from 0.65 to 0.78, and gold-page citation accuracy from 61% to 84%.
  The cost is roughly double the latency (1.2 s to 2.3 s).
- **The recommendation is a choice, not a single winner:** **hybrid** is the
  cheaper default; **hybrid + rerank** is the one to use when the quality of the
  cited source matters more than latency.

### Chunk size: a real trade-off, not a winner

Holding retrieval at hybrid and varying chunk size (evidence for the chunking
decision, which is an owner call). This sweep ran on the three PDF documents,
before the GitLab filing joined the corpus, so it is not directly comparable to
the tables above:

| Chunking | Retr hit% | Recall@k | nDCG@k | RAG acc% | Cite% | Latency |
|---|---|---|---|---|---|---|
| 256 / 32 | 91.7 | 0.875 | 0.689 | 94.4 | 66.7 | 1.29s |
| 512 / 64 | 91.7 | 0.833 | 0.713 | 92.6 | **79.2** | 1.38s |
| 1024 / 128 | 91.7 | 0.833 | **0.754** | **96.3** | 66.7 | 1.45s |

Retrieval hit rate is **flat** across chunk sizes: hybrid finds the right page
regardless. The trade-off is downstream: **larger chunks (1024) give the best
answer accuracy** (more context per hit; the prose-heavy RAG paper climbs to
93.8%), while **smaller/medium chunks (512) give the best citation precision**
(a chunk maps to one page more cleanly; 1024-token chunks span more and cite less
precisely). There is no dominant setting. The right choice depends on whether
answer accuracy or citation precision matters more for the use case, and with 27
questions none of these differences is significant.

## 4. Baseline comparison: where retrieval earns its keep

In the current hybrid run (`f52478f`, the file the CI offline gate recomputes),
the corpus answer score is **94.3%** against a no-retrieval baseline of **38.6%**
(**+55.7 pts**; paired bootstrap 95% CI [38.6, 72.9]), with faithfulness **0.971**
and no hallucinated answer on the 4 unanswerable questions. The score gives a
`partial` verdict half credit. Counting only `correct` verdicts, RAG is right on
**31 of 35** (88.6%) and the baseline on **11 of 35** (31.4%). Both readings are
in `evals/results/offline_check.json`. The lift is uneven by document:

- **Apple 10-K**: baseline 18.2%. The model does not hold FY2023 figures, so
  retrieval does nearly all the work.
- **RAG paper and Bitcoin whitepaper**: baselines 37.5% and 68.8%. These are
  famous documents the model partly memorised in pretraining, so retrieval adds
  less.
- **GitLab FY2026 10-K**: RAG 93.8% against a 37.5% baseline. The filing is newer
  than the model, so its specific figures ($955.2M revenue, 2,580 team members)
  cannot have been memorised.

With 8 to 11 questions per document these per-document numbers are indicative
only, but the pattern is the expected one: retrieval matters most for private,
specific, or recent data, and least for well-known public text.

### Correction: the low HTML "citation accuracy" was a broken metric

An earlier version of this report claimed citation accuracy on the GitLab filing
was poor (~29% vs ~75% on PDFs) and blamed unpaginated HTML. **That conclusion was
wrong, and the way it was found is worth recording.**

Investigating the six "misses" showed the gold page had usually *been retrieved*
and the answer was correct. The model had simply cited a different retrieved
page. Checking each cited page against the source document found that **all six
genuinely contain the fact**. Example: total revenue ($955,224K) appears in both
the Business overview (block 10) and MD&A (blocks 93–94); the gold list named
only the MD&A blocks, so a correct citation scored as a miss.

The metric was measuring **gold-set coverage, not citation fidelity**. In a
148-block filing, facts repeat across sections, so a hand-listed gold page is a
poor oracle.

The fix was to correct the *measurement*, not to widen the gold lists. Quietly
broadening gold data until a number improves is how metrics stop meaning
anything. Two citation metrics are now reported separately:

- **`citation_accuracy_pct`** (gold-based): kept, but documented as a strict
  **lower bound**, because a citation can be correct yet not match the curated list.
- **`citation_supported_pct`** (new): is every cited page one the model was
  actually shown? This catches *fabricated* page numbers and needs no gold
  curation. It does not check that the cited page supports the claim, only that
  the model saw it, so it is a necessary condition for a good citation rather
  than a measure of one.

**Section anchors** were also added while investigating this (`Item 1A. RISK
FACTORS` etc., detected from the text stream since filings use styled spans, not
heading tags). They make provenance human-meaningful in the API and UI and give
the generator section context, but, measured honestly, they did **not** move
answer accuracy or the citation metric. They are justified as provenance, not as
a fix to a metric that turned out not to be broken in the first place.

## 5. Grounding held

All four unanswerable questions were correctly declined under hybrid. Four is too
few to estimate a hallucination rate, so read this as four worked examples rather
than a 0% figure. The sharpest case: asked to confirm Bitcoin's "21 million
maximum supply" (a real fact that the whitepaper does not state), the RAG system
declined while the no-context baseline confidently asserted it. Faithfulness
(answer supported by the retrieved context) averaged **0.971** across the corpus.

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
  block, not a printed page, which is a real limitation of unpaginated sources.

## 6b. How the numbers are kept honest (rigor)

Measuring is only half of it; the numbers also have to be *trustworthy*.

- **Statistical honesty.** Every accuracy is reported with a bootstrap 95% CI, and
  configs are compared with a **paired bootstrap significance test** (`evals/stats.py`).
  At N≈35 a 7-point gap is not significant, and the sweep says so explicitly
  rather than implying a winner that is within noise.
- **Determinism, partly.** Generation and judging run at **temperature 0**.
  Retrieval is deterministic (identical pages on all 35 questions across runs),
  but hosted generation is not byte-identical at temperature 0: between two runs
  of the same pipeline, 6 of 35 RAG answers changed wording, though no verdict
  changed. See section 8.
- **Reproducibility / provenance.** Each run is stamped with the **git SHA** and
  **dataset/corpus content hashes**, so any number can be traced to exact code + data.
- **Regression gate, and what it does not cover.** GitHub Actions runs two keyless
  checks on every push. `evals/offline_gate.py` rebuilds every summary number from
  the stored per-question rows of the committed run (re-parsing citations,
  recomputing retrieval metrics, scores and CIs with the current code) and fails
  if any number drops below the committed value or the bars in `thresholds.json`.
  `evals/bm25_check.py` rebuilds BM25 retrieval from the four source documents and
  fails if it falls below the BM25 leaderboard row. Neither re-asks the model, so a
  change that makes generated answers or dense retrieval worse is **not** caught
  on push. That needs `regression_gate.py --run` (paid OpenAI calls), which
  `live-eval.yml` runs only when started by hand with an API key.
- **Adversarial robustness.** `evals/robustness.py` injects "ignore your instructions"
  text into retrieved passages and confirms the system treats context as data, not
  commands (**3/3 probes resisted**).
- **Judge validation.** `evals/judge_validation.py` scores the LLM judge against a
  human-labelled subset (Cohen's κ) with a confusion matrix. The tooling exists but
  the human labels have not been collected, so the judge is **not yet validated**.

## 7. Limitations (stated plainly)

- **Small seed sets** (8 to 11 questions per document): enough to drive strategy
  decisions, not a published benchmark. Headline numbers for public copy need the full
  owner-authored question set through this same harness.
- **Judge = generator family** (`gpt-4o-mini`). `judge_ensemble` supports a
  cross-model panel and `judge_validation.py` measures Cohen's κ against human
  labels, but the human labels still need to be written (template is generated).
- **Gold-page coverage**: `citation_accuracy_pct` is a strict lower bound, because
  facts repeat across pages, so correct citations can miss a curated gold list (see the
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

| metric | granite3.3:8b (local) | gpt-4o-mini | difference (paired) |
|---|---|---|---|
| answer accuracy | 92.9% [85.7, 98.6] | 94.3% [88.6, 98.6] | -1.4, 95% CI [-7.1, +2.9], p = 0.77 |
| no-retrieval baseline | 30.0% | 38.6% | -8.6, p = 0.09 |
| retrieval lift | +62.9 pts | +55.7 pts | +7.1, 95% CI [-4.3, +20.0], p = 0.31 |
| retrieval hit rate | 87.1% | 87.1% | 0 |
| answers that cite any page | 29 of 35 | 31 of 35 | |
| cited only pages it was shown | **79.3%** (23 of 29) | **100%** (31 of 31) | **-20.7** |
| cited a gold page | 67.7% (21 of 31) | 61.3% (19 of 31) | +6.4 |
| unanswerable questions declined | 4 of 4 | 4 of 4 | |
| faithfulness | 1.00 | 0.971 | +0.03 |
| avg latency | 9.35 s | 1.26 s | +8.1 |

The two citation rows were re-scored on 2026-09-22 from the answers stored in the
run files, after the parser fix described below. No model was re-run.

**None of the accuracy differences is a result.** The paired difference in answer
accuracy is -1.4 points with a 95% interval from -7.1 to +2.9, and only three of
the 35 verdicts differ between the two models. The baseline gap (p = 0.09) and the
difference in lift (p = 0.31) are not significant either, so "retrieval mattered
more to the smaller model" is a direction worth testing on a larger set, not a
finding. At this size, the honest reading is that a local 8B open-weight model
answered this corpus about as well as the hosted one.

**The citation difference is real, and it is four times larger than first
reported.** Granite cited a page it had never been shown in 6 of the 29 answers
where it cited anything. gpt-4o-mini did so in none of 31. The first version of
this section said 5%, because the citation parser only understood `[p.12]`.
Granite often copied the prompt's placeholder instead (`[p.<1>, p.<38>]`) or put
several pages in one bracket (`[p.23, p.38]`), and the parser read those answers
as uncited. Nine of Granite's 29 citing answers were invisible to the metric, and
five of its six unsupported citations were among them. The same bug made Granite
look 16 points worse than gpt-4o-mini at citing a gold page; parsed correctly it
is 6 points better, which is within noise. The parser now reads these formats
(`docintel.generate.parse_citations`, tested on these Granite answers verbatim),
and no gpt-4o-mini number changes, because gpt-4o-mini always used the exact
format.

**Four of Granite's six unsupported citations point at page 1**, which none of
those questions retrieved. One plausible reading is that the `[p.<n>]` placeholder
in the prompt is being read as a passage number rather than a page number. A
prompt that shows a concrete example (`[p.12]`) would test that.

**Two caveats.** Latency compares a laptop to a hosted API and is not an
infrastructure comparison. Cost is not reported: `_cost()` returns 0.0 for models
absent from `PRICING`, so the near-zero figure for Granite is an artifact of the
price table, not a measured saving.

**Run-to-run variation, measured rather than assumed.** An earlier version of this
section explained the accuracy tie by saying the same gpt-4o-mini configuration
had returned both 94.3% and 95.7%. That comparison was not like for like: the
95.7% run came before section anchors were added to the GitLab passages, so its
prompts were different. Comparing the two runs made after that change (same
dataset and corpus hashes): retrieval returned identical pages for all 35
questions, 6 of the 35 RAG answers changed wording, and no RAG verdict changed.
The no-retrieval baseline, which writes longer free-form answers, changed wording
on 23 questions and verdict on 2, moving from 40.0% to 38.6%. So at temperature 0
the RAG score held still across these two runs and the baseline did not. Two runs
is not a noise estimate. Measuring it properly means repeating each configuration
several times.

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
