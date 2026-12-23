# Paper plan

*Proposal, 2026-09-22. Nothing here is decided until Michael makes the four calls
under "Decisions" at the bottom. Written by Claude after an audit of the repo; the
research question, hypotheses and prose of the paper itself are Michael's.*

## Where the project stands

The harness is the strong part: retrieval and generation scored separately,
paired bootstrap tests, provenance hashes on every run, a CI gate that
recomputes the committed scores and replays BM25 retrieval on every push. What it
measures is the weak part.

- **The questions are easy and few.** 35 questions over 4 documents, almost all
  single-fact lookups ("In what U.S. state is GitLab incorporated?"). Two of the
  four documents, the Bitcoin whitepaper and the RAG paper, are among the most
  reproduced texts on the internet.
- **The only baseline is one retrieval has to beat.** Closed-book answering of
  document-specific questions loses by construction, so "+55.7 points" says little.
  All four documents fit in `gpt-4o-mini`'s 128K window (the largest, GitLab's
  10-K, is 93K tokens), so the question a reader actually has, *why retrieve at
  all?*, was never tested.
- **Several metrics are anecdotes.** Hallucination is 0 of 4 questions, prompt
  injection 3 of 3, and the judge has never been checked against human labels.
- **Two citation metrics have been wrong**, both found by reading answers one at
  a time: the gold-page metric measured the answer key (July), and the citation
  parser could not read loosely formatted citations, which hid most of Granite's
  unsupported ones (fixed 2026-09-22, see the evaluation report, section 8).
- **It looks like other projects.** Public repositories already do hybrid RAG over
  10-K filings with cited answers and an ablation harness. Framed as a platform,
  this project is one more of them.

A paper forces one question, one set of numbers, a related-work section that shows
the field is understood, and claims sized to the data.

## Proposed research question

> Three years after FinanceBench, does better retrieval close the gap to reading
> the whole filing?

FinanceBench (Islam et al., 2023) tested GPT-4-Turbo on 150 questions over real
SEC filings. With the filing's own vector store it answered **50%** correctly; with
the filing in the context window, **79%**; given only the evidence page, **85%**;
closed book, **9%** (their Table 2). Their retrieval was dense-only through
LangChain, Chroma and `text-embedding-ada-002`, their long-context input was cut
at about 95K tokens, and each configuration's answers were graded by one person
with no agreement figure.

No paper found in a 2026-09 search re-runs that full comparison (closed book,
per-document store, long context, oracle) with newer models. The closest is Leng
et al. (2024), which varies the amount of retrieved context on FinanceBench as one
of three datasets. This repo already has most of what the comparison needs: hybrid
and reranked retrieval, one collection per document (FinanceBench's "single store"
setting), page citations, a judge and paired statistics.

Working titles:

- *Retrieve or Read? Revisiting FinanceBench's Retrieval vs. Long-Context Gap*
- *Does Better Retrieval Close the Gap? Retrieval and Long Context on SEC Filings, with Error Bars*

**Hypotheses come first.** Michael writes 2 to 4 falsifiable hypotheses, dated and
committed before any run. That is what separates a study from a sweep.

## Design

### Data

1. **FinanceBench open sample.** 150 questions over 84 filings from 32 companies
   (64 10-K, 8 10-Q, 6 8-K, 6 earnings reports). 50 domain-relevant, 50
   novel-generated, 50 metrics-generated (36 of those need arithmetic). Every
   question has evidence text and an evidence page number. Hugging Face lists the
   license as CC-BY-NC-4.0; the PDFs are only in the GitHub repo (368 PDFs, about
   705 MB, of which the sample needs 84). **Trap:** the README says evidence pages
   count from 0 and the paper's appendix says from 1. Check against the text
   before scoring retrieval.
2. **A post-cutoff control set (Michael writes it).** About 40 questions over 4 or
   5 filings published after the generator's training cutoff, mirroring the three
   question types, with about 10% unanswerable. FinanceBench has been public since
   November 2023 and may be in newer models' training data. Closed-book accuracy
   on the two sets separates memorization from retrieval. The 8 GitLab FY2026
   questions are the seed.
3. **The current 35 questions become the pilot study** in an appendix, together
   with the two citation-metric failures. They stop being the headline.

### Conditions

Same generator, prompt, temperature and citation format in every row.

| Condition | What the model sees |
|---|---|
| closed book | the question only |
| dense | top-k chunks by embedding similarity |
| BM25 | top-k chunks by keyword score |
| hybrid | dense and BM25 fused by reciprocal rank fusion |
| hybrid + rerank | the hybrid pool, reordered |
| long context | the whole filing |
| oracle | only the evidence pages |

Optional: FinanceBench's "shared store" (every filing in one index, so retrieval
must also find the right document). It was their worst setting at 19%.

Long context needs a generator whose window holds the longest filing, and at least
one sample filing runs past 300 pages. Either use such a model for every condition,
or restrict the long-context comparison to filings that fit and say so.

### Metrics

- **Answer outcome:** correct, incorrect, or refused, as FinanceBench reports it, so
  results line up with their Table 2. Partial credit is reported separately; today
  "accuracy" silently scores `partial` as half.
- **Judge validation:** Michael labels about 120 answers, stratified by condition
  and shown without the condition name. Report Cohen's κ and the confusion matrix.
  If agreement is poor, fix the judge before reporting anything.
- **Citation support:** for each cited page, does that page support the answer?
  Judged, then spot-checked by Michael on about 50. Also report citations to pages
  never shown, and evidence-page matches (a lower bound).
- **Retrieval:** evidence-page recall@k.
- **Cost and latency:** measured tokens times a dated price table; p50 and p95.

### Statistics

- Paired comparisons on the same questions, bootstrapped by filing, since
  questions from one filing are not independent (Miller, 2024).
- Three repeats per condition. Report the mean and the range, and separate
  generation drift from judge drift by re-grading one fixed set of answers.
- Pre-specify the comparisons that matter (long context against the best
  retrieval condition; hybrid + rerank against dense; each against closed book)
  and Holm-correct the rest.
- **State the minimum detectable effect.** With 150 paired questions, a true
  difference smaller than roughly 7 to 12 points will usually not reach
  significance, depending on how often two conditions disagree on a question. On 40 post-cutoff
  questions only large effects are visible.

### Analyses

- Cost against accuracy, as a frontier figure with confidence intervals.
- Accuracy by question type and document type.
- An error taxonomy on a sample of failures, coded by Michael: retrieval miss,
  wrong period or line item, arithmetic, refusal, judge error.
- Long-context accuracy by where the evidence sits in the filing (Liu et al.,
  2024), which is free to compute because evidence pages are known.
- Contamination: closed book on FinanceBench against the post-cutoff set.
- Citation metrics: how often an evidence-page mismatch is still a supported
  citation, and what a format-strict parser misses.

## Outline (6 to 8 pages plus appendix)

| Section | First draft |
|---|---|
| Abstract, 1 Introduction | Michael |
| 2 Related work | Claude, from the verified list below; Michael edits |
| 3 Setup: data, systems, metrics, judge validation, statistics | Claude (factual) |
| 4 Results | generated tables; Michael writes the prose |
| 5 Analysis | Michael, from the error coding |
| 6 Limitations | Michael, Claude reviews |
| 7 Conclusion | Michael |
| Appendix: prompts, per-question results, reproduction, pilot study | Claude |

**Every number in the paper comes from a results file through a script
(`paper/tables.py`), never typed by hand.** The repo's documents drifted apart
because each one quoted a different run; the paper cannot be allowed to.

## What exists and what has to be built

Exists: PDF and HTML ingestion, per-document collections, four retrieval
strategies, cited generation, the judge, paired bootstrap, provenance, the CI gate,
a tolerant citation parser.

To build (Claude):

- FinanceBench loader: fetch the 84 PDFs, map questions and evidence pages, check
  the page indexing.
- Long-context and oracle conditions in the harness.
- A `refused` verdict and judged citation support.
- Repeats, the clustered bootstrap, Holm correction.
- Results to LaTeX tables and figures; an arXiv-style LaTeX skeleton that builds
  locally (Tectonic) or on Overleaf.
- A prompt that shows a concrete citation (`[p.12]`) instead of the `[p.<n>]`
  placeholder that Granite copied literally.

To do (Michael):

- The four decisions below, then the hypotheses, before any run.
- The post-cutoff question set (about 40).
- Judge labels (about 120) and citation spot-checks (about 50).
- Error coding on a sample of failures.
- First drafts of the abstract, introduction, results prose, analysis and conclusion.

## Budget and time

- **API spend:** roughly $20 to $50, mostly the long-context runs. Check current
  prices before choosing the model. **The OpenAI key on this machine has no
  credits left** (every call on 2026-09-22 returned `insufficient_quota`), so
  nothing can run until that changes.
- **Michael:** about 6 to 8 hours writing questions, 3 to 4 labelling, 2 coding
  errors, 10 to 15 writing.
- **Claude:** two or three sessions of harness and paper infrastructure.
- **Calendar:** three to four weeks at a steady pace.

## Name

"Universal Document Intelligence Platform" has two problems. *Document
Intelligence* is Microsoft's product name (Azure AI Document Intelligence,
formerly Form Recognizer), which is awkward on a Microsoft application. And
*Universal* and *Platform* promise a breadth the project never had.

| Option | Why |
|---|---|
| **Retrieve or Read** (`retrieve-or-read`) | Names the research question, so the paper, repo and résumé line say the same thing. No existing paper or project with that title turned up. |
| **Exhibit** | SEC filings have exhibits, and an exhibit is evidence. A product-style name that fits the cited-answer tool. |
| **FilingQA** | Plain and descriptive. Nothing to explain, nothing to overclaim. |

Renaming the GitHub repository keeps a redirect from the old URL, but update the
site entry, the résumé header and `pyproject.toml` anyway. The `docintel` package
name can stay.

## Cleanup that does not depend on the decisions

- README: one paragraph on what it is, one generated results table, how to
  reproduce, a link to the paper. The feature checklist goes.
- Fold `ROADMAP.md`, `LEARN.md` and `evals/README.md` into the README and a
  `docs/ARCHITECTURE.md`. The evaluation report becomes the paper's pilot appendix.
- `CLAUDE.md`: keep the project rules; move personal tool preferences, such as the
  line about co-author trailers, into user-level config. Using Claude Code is
  normal and not something to hide. A project file just is not the place for it.
- Site entry: once the paper exists, about 500 words that lead with its finding
  and link the PDF, rather than 2,200.

## Related work (verified 2026-09-22)

- Islam et al. 2023. FinanceBench: A New Benchmark for Financial Question Answering. arXiv:2311.11944.
- Lewis et al. 2020. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS 2020. arXiv:2005.11401.
- Cormack, Clarke and Buettcher 2009. Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. SIGIR '09, 758-759.
- Xu et al. 2024. Retrieval meets Long Context Large Language Models. ICLR 2024. arXiv:2310.03025.
- Li et al. 2024. Retrieval Augmented Generation or Long-Context LLMs? A Comprehensive Study and Hybrid Approach. EMNLP 2024 Industry. arXiv:2407.16833.
- Leng et al. 2024. Long Context RAG Performance of Large Language Models. arXiv:2411.03538 (NeurIPS 2024 workshop).
- Liu et al. 2024. Lost in the Middle: How Language Models Use Long Contexts. TACL 12, 157-173. arXiv:2307.03172.
- Gao et al. 2023. Enabling Large Language Models to Generate Text with Citations (ALCE). EMNLP 2023. arXiv:2305.14627.
- Es et al. 2024. RAGAs: Automated Evaluation of Retrieval Augmented Generation. EACL 2024 Demos. arXiv:2309.15217.
- Zheng et al. 2023. Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. NeurIPS 2023 Datasets and Benchmarks. arXiv:2306.05685.
- Miller 2024. Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations. arXiv:2411.00640.
- Atil et al. 2025. Non-Determinism of "Deterministic" LLM System Settings in Hosted Environments. Eval4NLP 2025. arXiv:2408.04667.
- He and Thinking Machines Lab 2025. Defeating Nondeterminism in LLM Inference. Connectionism, 10 September 2025.
- Chen et al. 2021. FinQA: A Dataset of Numerical Reasoning over Financial Data. EMNLP 2021. arXiv:2109.00122.
- Reddy et al. 2024. DocFinQA: A Long-Context Financial Reasoning Dataset. ACL 2024 (short). arXiv:2401.06915.

Seen in the same search, not yet verified: the LOFin benchmark from the HiREC paper
(arXiv:2505.20368) and "Context Length Alone Hurts LLM Performance Despite Perfect
Retrieval" (arXiv:2510.05381).

## Decisions (Michael)

1. **Direction.** The FinanceBench revisit above (recommended), a larger version of
   the current corpus, or a methods-only paper on noise and citation metrics.
2. **Name.** One of the three above, or another.
3. **Model and budget.** Which generator runs every condition, and adding API
   credit (or switching provider).
4. **Where it goes.** An arXiv preprint (a first cs.CL submission can need an
   endorser, which an Olin professor could provide) or a PDF on the site.
