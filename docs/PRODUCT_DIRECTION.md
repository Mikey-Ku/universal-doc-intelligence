# Product direction: sell the checking, not the answering

*Written 2026-09-22 from six parallel research passes. Every number here traces to a
source that was opened and read on that date. This is a recommendation, not a decision.*

---

## The thesis in one sentence

Producing an answer or an extracted field from documents is now commodity; knowing
which of those outputs is wrong is not, and that is the thing people are already paying
humans to do.

## What the evidence says

Six independent research passes, looking at different things, landed on the same seam.

**Confidence is broken, and everyone knows it.**

- A team measured 99.7% of extracted fields correct across several hundred receipts and
  still reviewed every one by hand, because the model cannot flag its own errors
  ([HN 46346871](https://news.ycombinator.com/item?id=46346871), 2025-12-21).
- Handwritten table extraction at about 95%, where model confidence scores were
  described as useless and uncorrelated with the mistakes
  ([HN 47654175](https://news.ycombinator.com/item?id=47654175), 2026-04-05).
- A practitioner measured models inventing values for fields absent from the document
  11% to 40% of the time depending on the API
  ([HN 49536697](https://news.ycombinator.com/item?id=49536697), 2026-09-02).
- Academically the same: every off-the-shelf confidence signal, log probabilities,
  verbalized confidence, self-consistency, collapses toward all-positive at practical
  thresholds ([arXiv 2606.24420](https://arxiv.org/abs/2606.24420), 2026-06-23).

**Nobody publishes a number, and the numbers that exist are inflated.**

- No vendor in ten document verticals publishes a reproducible citation-accuracy figure.
- Stanford RegLab measured 17% to 34% hallucination in legal tools marketed as
  hallucination-free ([arXiv 2405.20362](https://arxiv.org/abs/2405.20362)).
- One OCR vendor claims 96.12% on tables and scores 60.6 on an independent benchmark.
- An audit of the main document-parsing benchmark found 12.08% of its scored blocks were
  themselves wrong ([arXiv 2605.07492](https://arxiv.org/abs/2605.07492), 2026-05-08).

**Vendor models regress silently and buyers cannot see it.** A fine-tuned extractor on
Google Document AI fell from F1 0.916 to 0.086 on a version bump while the untuned
baseline scored 0.986; a UiPath user watched confidence decay with nothing changed on
their side. Both threads ended with no vendor fix.

**And the customers are asking for exactly this.** Reducto's design partners asked for
per-field accuracy scoring and an evaluation surface rather than better raw extraction
([Launch HN](https://news.ycombinator.com/item?id=44356799), 2025-06-23). Harvey's
cofounder argued publicly that legal AI does not need zero hallucinations to be useful,
as long as citations and checking are there.

## What people are openly asking someone to build

From a sweep of Hacker News, newsletters and GitHub over June to September 2026. These
are unanswered questions, not inferred needs.

1. **A retrieval-method picker wired to evals.** Someone asked why no tool helps you
   choose a retrieval method and measure whether the choice helped; the author of the
   post agreed it was a good idea and nothing exists
   ([HN 49445727](https://news.ycombinator.com/item?id=49445727), 2026-08-26). This repo's
   ablation sweep is most of that tool already.
2. **Deterministic citation extraction.** Someone asked whether the fix is giving the
   model a tool that copies exact spans with links, instead of restating sources
   stochastically ([HN 49536201](https://news.ycombinator.com/item?id=49536201),
   2026-09-02). No reply. This should be how the verifier works internally.
3. **A trusted current OCR benchmark.** Practitioners running thousands of pages asked
   outright which evaluation to believe and got no usable answer
   ([HN 48645152](https://news.ycombinator.com/item?id=48645152), 2026-06-23).

The same sweep found no high-engagement technical thread on citation faithfulness in
four months, while KPMG and PwC both withdrew reports over hallucinations, and a
financial-press test found chatbots wrong on most financial queries. The attention is on
harnesses, agent security and cost; the correctness of citations is unattended.

**One caution from the same sweep:** standalone evaluation startups are widely considered
a poor business ([HN 48637868](https://news.ycombinator.com/item?id=48637868),
2026-06-22), and the platform consolidation above is the proof. That is an argument for
shipping this as an open library plus a published benchmark, and for entering a specific
workflow later, rather than selling "evals" as a category.

## The product

**Spotcheck (working name, check availability): tell me which outputs to review.**

- **In:** a batch of model outputs (extracted fields, or answers with the passages they
  cite) plus the source documents.
- **Out:** a per-item verdict, supported / unsupported / uncertain, with the span that
  supports it, and a review queue ranked so the likely errors are at the top.
- **The number it sells on:** review 10% of the items, catch 90% of the errors. That
  sentence is the product, and it is measurable on public data before anyone is asked
  to pay.
- **Method:** disagreement between two or three frozen models, entailment of each claim
  against its cited span, and calibration on a labeled sample. A single-author paper
  already reached 0.928 AUC and 99.1% accuracy at 80% coverage using public datasets.
  Citations are located by copying exact spans rather than letting the model restate
  them, which is the fix a practitioner asked for and nobody answered.
- **The escalation pattern is already production practice.** LlamaIndex parsed 84 SEC
  filings, 12,013 pages, with a cheap parser in 32 seconds and sent only 2 pages to an
  expensive vision model (2026-09-11). Cheap first pass, expensive second pass on the
  uncertain remainder, is exactly what a calibrated confidence signal enables.
- **The second surface, same engine:** re-run the labeled sample against the vendor on a
  schedule and alert when their model drifts.

**Why this shape and not a better extractor:** the accuracy bar for regulated document
work is about 99%, and roughly 80% where nothing is regulated. Current models sit in
between on messy inputs. A confidence layer is how an 80% model becomes a 99% workflow,
because the human reads the top of a ranked queue instead of everything. Competing on
raw accuracy means competing with Reducto, Google and Mistral. Competing on knowing
what to trust means competing with nobody.

## Why now

1. The eval platform category consolidated in the last nine months: Dynatrace bought
   Arize for $915M, Cisco bought Galileo, ClickHouse bought Langfuse, Harvey bought
   Guardrails AI, and OpenAI is shutting down its hosted Evals on 2026-11-30. The
   surviving products ship scoring, not scorer validation.
2. The research infrastructure went dormant exactly as demand spiked. The main
   claim-verification leaderboard has not moved since August 2025, while a database of
   court decisions involving AI-fabricated citations reached 2,046 entries by
   2026-09-21.
3. A 770M-parameter checker scores within a point of GPT-4 on this task at roughly 400
   times less cost, and it is MIT licensed. The economics work for a small operator.

## The shortlist, scored

| Option | Demand evidence | Competition | Solo-buildable | Sellable number | Verdict |
|---|---|---|---|---|---|
| **Confidence and escalation for extraction** | Strongest of anything found | Vendor confidence exists and is measurably bad | Yes, public datasets | "Review 10%, catch 90%" | **Build** |
| **Per-claim verification for answers** | Deep research supports claims only 39% to 77% of the time | No developer API does this against your own sources | Yes | Same engine, second input shape | **Build second** |
| Drift watchdog on a vendor model | Vivid, unresolved | Nobody sells it | Yes, but needs customers | Alerts, not a benchmark | Fold in as a feature |
| Judge validation harness | Graders wrong about 20% of the time; no meta-eval repo over 35 stars | Empty | Yes | Reputation, not revenue | Ship as open source alongside |
| A vertical QA product on a public corpus | Real users, small budgets | Free incumbents at the generic layer | Yes | Depends on the trust layer anyway | Later, if at all |

## What this is not

Not a chatbot over documents. Not a better OCR model. Not an eval platform competing
with observability suites. Not an agent framework. If the demo looks like "upload a PDF
and ask a question", it has drifted.

## Build plan

**v0, two weeks: the measurement nobody published.** Take two or three public document
datasets, run two or three frozen open parsers over them, compute cross-model
disagreement, and measure how well each available confidence signal predicts an actual
error. Publish the table, the code and the harness. This is a weekend-scale experiment
that produces a number no vendor has published, and it is the distribution.

**v1, four weeks: the library.** One function that takes outputs plus sources and
returns per-item verdicts with spans, calibrated on a labeled sample the user supplies.
MIT licensed. Works offline with small models, because a real share of the demand is
from people who cannot send documents to a vendor.

**v2, on evidence of use: the service.** A hosted queue, the scheduled drift check
against a vendor, and a dashboard for a named workflow. This is where money enters, and
only after v0 and v1 show someone uses it.

**What carries over from this repo:** the harness that scores against a gold set, the
paired bootstrap, provenance stamps, the gate that fails a build, the tolerant citation
parser, and the two occasions when a metric here turned out to be lying. That last part
is the credibility, and it should be written up rather than buried.

## If the benchmark is the distribution, build it the way the ones that stuck were built

A study of benchmarks created by individuals and small teams (SWE-bench, MTEB,
Terminal-Bench, tau-bench, ARC-AGI, BFCL, Aider polyglot) found five things separating
the ones labs report from the ones that faded.

1. **Name a capability the existing benchmarks cannot touch, and say so plainly.** That
   is the entry ticket, not a novel method.
2. **The clearest adoption signal is a lab cleaning your data rather than copying it.**
   OpenAI built SWE-bench Verified; Amazon AGI published tau2-bench-verified. Once a lab
   spends engineering effort on your dataset it is committed to reporting it.
3. **Maintenance decides survival.** MTEB, Terminal-Bench and SWE-bench were all pushed
   to this month. Aider's leaderboard froze in late 2025 and disappeared from lab posts;
   another with nine commits in a year is likewise absent.
4. **The unit that survives is the franchise, not the repo.** Every living one shipped a
   v2 and v3, because a benchmark that cannot re-harden gets gamed.
5. **Neutrality is the product.** Labs need a scoreboard they do not own, which is the
   entire opening for an individual.

**The sharpest technical wedge inside this, worth designing around:** judges and
detectors are decent at catching content that was added and close to coin-flip at
catching content that was *omitted*, measured at 0.79 to 0.94 versus 0.50 to 0.63
([arXiv 2608.31016](https://arxiv.org/abs/2608.31016), 2026-08-31). Omission is the
dominant failure in document work too: the field is absent from the page and the model
supplies a value anyway, measured at 11% to 40% depending on the API. A confidence layer
aimed specifically at absence, rather than at general plausibility, attacks the half
that everyone else is failing.

## Validating before building more

The evidence on this is unambiguous and worth following literally.

- Talk to about 30 people who do this work, before committing. The four signals that
  count are money from a stranger, continued use of a prototype, strong emotion, and
  cold inbound.
- Recruit 3 to 5 design partners from a much larger funnel, free for a fixed 2 to 3
  months, with written success criteria and a dated decision to go paid.
- Run the evaluation on their real documents before writing product code. 20 to 50 tasks
  drawn from real failures is the working size.
- The killed-it-too-late lesson: a bootstrapped clinical documentation product took
  seven years to reach four paying customers and $27,900 of revenue, and the founder
  named delayed customer discovery as the central regret.

## Pricing hypothesis

Every durable product in this space owns a named workflow for a named buyer and charges
per seat per year. None charge per document. Per-page pricing is where the commodity
lives, and it is not even falling: one OCR vendor went from $1 to $2 to $4 per thousand
pages as quality rose.

Reference points read on 2026-09-22: Paxton $499/user/month, Clearbrief $300/user/month,
Freed $39 to $119 per clinician/month, Concord $499/month including five users, Sensible
$449/month for 750 documents, Textract $1.50 per 1,000 pages, Reducto $10 to $40 per
1,000 pages.

The hypothesis to test: a per-seat price for the person who owns the review queue, not a
per-page price for the documents that flow through it.

## Distribution

Open source plus Hacker News is still the channel that works for developer tools. One
company reported 25,000 to 35,000 visitors from front-page posts on the way to $1M ARR
with no paid advertising; another traced its first thousand users to HN plus GitHub
trending. Front-page odds have measurably fallen since 2025, so the post needs to carry
a result rather than a launch. That is what the v0 benchmark is for.

Search is not a channel any more for something new: small publishers lost about 60% of
search referrals in two years, and when an AI summary appears, clicks fall from 15% to
8% with 1% clicking a link inside the summary.

## Risks and kill criteria

- **The ceiling.** Claim-level checking tops out near 77% on hard benchmarks and
  degrades past about 5,000 characters. Do not hide this. A ranked review queue is
  useful well below perfect, and publishing the limit honestly is the differentiator.
- **Margins.** AI products run 45% to 53% gross margin against 75% to 85% for classic
  software. Every design choice should cut inference cost, which is what the small
  MIT-licensed checker is for.
- **Free incumbents.** If an observability suite ships scorer validation, the open-source
  library still stands but the service does not. Watch for it.
- **Kill criteria:** if 30 conversations produce no one who currently pays a human to
  re-check outputs, stop. If the v0 measurement shows vendor confidence signals are
  already good enough, stop.

## Open questions

1. Which document domain to run v0 on, given the datasets are public either way.
2. Whether to publish the benchmark under this repo's name or a new one.
3. The name.
4. Whether the drift watchdog is part of v1 or waits for a paying user who asks.
