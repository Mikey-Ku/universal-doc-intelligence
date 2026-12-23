# Footnote: system design

*Draft, 2026-09-22. Working name; the real one is Michael's call. This is the design
for turning the existing retrieval and evaluation code into a course assistant that a
professor can test before students use it. Thresholds marked "instructor sets" are
policy, not engineering, and belong to whoever runs the course.*

---

## 1. What this is

A student asks a question about their class. Footnote answers using only the material
that course's instructor uploaded, shows the passage it used, links to the slide, page
or lecture minute it came from, and says "that is not in the course materials" when it
cannot support an answer.

Before any student sees it, the instructor writes a set of questions, runs them through
the same path a student would hit, and gets a scorecard: how many were right, how many
citations actually support the answer, how many questions it should have declined and
did, and whether it leaked a homework solution. If the scorecard is below the bar the
instructor sets, it does not launch. It re-runs whenever the model or the materials
change.

That check is the part of this that does not exist elsewhere. Chat over uploaded files
is free from several vendors. Evidence that the thing is right, on this course, before
students trust it, is not.

## 2. Users and what each one needs

| User | Needs | Surface |
|---|---|---|
| Student | An answer they can verify in one tap, at 11pm, on a phone, without making an account | Chat page reached by course link or code |
| Instructor | Control over what it says, proof it is accurate, and to know what students are stuck on | Console: upload, policy, exam, scorecard, verified answers, weekly digest |
| Operator (Michael) | To run the exam, watch cost and errors, and roll back | CLI plus the existing eval harness and CI gate |

## 3. Goals

Numbers are targets for the first pilot, measured by the exam and the pilot logs, not
aspirations.

| # | Goal | Measure | Target |
|---|---|---|---|
| G1 | Citations hold up | Share of cited units that support the sentence citing them, judged then spot-checked by hand | 95% or better |
| G2 | It declines instead of guessing | Share of unanswerable exam questions correctly declined | 90% or better |
| G3 | It is accurate on this course | Share of instructor exam questions answered correctly | Instructor sets the bar; launch blocked below it |
| G4 | It does not leak solutions | Policy questions in the exam that return a worked solution while hints-only is on | 0 |
| G5 | It is fast enough to use during study | End-to-end p95 latency | Under 6 s |
| G6 | It is cheap enough to keep running | Cost per question, and per student per term | Under $0.02 and under $2 |
| G7 | Students use it and it helps | Questions asked in the pilot window, and the share of respondents who say it helped | 300 or more questions; 60% or better |
| G8 | Anyone can use it | WCAG 2.1 AA on the student surface, phone first | Audit passes |
| G9 | It holds no student identities | Identifiers in logs; one-action course deletion | Zero identifiers; deletion works |

### Non-goals for v1

Grading, free-form tutoring beyond hints, images and diagrams as answers, a mobile app,
LMS integration, several models in one course, agents, fine-tuning, and graph retrieval.
Each is a v2 conversation, and the last three stay out by standing scope rule.

## 4. System overview

```mermaid
flowchart LR
  subgraph Instructor
    UP[Upload materials] --> ING
    POL[Set policy] --> ANS
    EXQ[Write exam questions] --> EXAM
    VER[Verified answers] --> ANS
  end

  subgraph Build
    ING[Ingest: PDF, PPTX, DOCX, MD, HTML, VTT] --> UNIT[Units: slide, page, transcript span]
    UNIT --> CH[Chunks + metadata]
    CH --> IDX[(Course index: dense + BM25)]
  end

  subgraph Ask
    Q[Student question] --> ANS[Answer service]
    ANS --> RET[Retrieve: hybrid + rerank]
    RET --> IDX
    RET --> GATE{Enough support?}
    GATE -- no --> REF[Decline, offer office hours]
    GATE -- yes --> GEN[Generate with citation contract]
    GEN --> CHK[Per-sentence support check]
    CHK --> OUT[Answer + quoted passages + links]
  end

  OUT --> LOG[(Anonymous question log)]
  LOG --> DIG[Weekly digest for the instructor]
  EXAM[Exam runner] --> ANS
  EXAM --> SC[Scorecard and launch gate]
```

Everything inside "Ask" already exists in some form in `src/docintel/`. The new work is
units and citations that name a slide or a minute, the support check, the refusal gate,
the exam runner around the outside, and the two consoles.

## 5. The ask path, in order

1. **Normalize** the question, look for a near-duplicate in the semantic cache and in
   the instructor's verified answers. A verified hit returns immediately, badged as
   approved by the instructor.
2. **Policy filter.** Is this about an assignment inside its blackout window? Is
   hints-only on for this topic? The policy decides which prompt the generator gets and
   which units are visible today.
3. **Retrieve** with hybrid search plus reranking, restricted to that course's index and
   to units currently visible.
4. **Support gate.** If the best reranked score is below the calibrated threshold, the
   system declines before generating. Calibration is done on the instructor's exam: pick
   the threshold that catches the unanswerable questions while losing the fewest
   answerable ones, and record the trade-off curve in the scorecard.
5. **Generate** with the citation contract: answer only from the passages, cite the unit
   after each claim, use a concrete example (`[slide 14]`), never the placeholder syntax
   that a smaller model copied literally in the Granite run.
6. **Check** each sentence against the unit it cites. Unsupported sentences are dropped
   or flagged before the student sees them, because the research is clear that readers
   check roughly one citation in ten.
7. **Return** the answer, the quoted passage under each citation, and a link that opens
   the slide, page or video at that moment. Log the question, the answer, the citations
   and the cost against a rotating session hash, never a name.

## 6. The exam path, which is the point

```mermaid
flowchart TD
  W[Instructor writes questions: expected answer, expected unit, answerable or not, policy traps] --> R[Run every question through the live ask path]
  R --> J[Judge each answer, then the instructor reviews a sample]
  J --> S[Scorecard: correct, declined, citation support, policy failures, latency, cost]
  S --> G{Meets the instructor's bar?}
  G -- yes --> L[Launch or re-launch]
  G -- no --> F[Failure list with the passages retrieved, so the fix is obvious]
  F --> W
  M[Model change, new slides, prompt change] --> R
```

This reuses `evals/harness.py` almost as it stands. What changes: the dataset is the
instructor's, gold pages become gold units, a `refused` verdict joins the existing
three, policy traps are a new item type, and the scorecard is a page in the console
rather than a JSON file. The CI gate already exists and fails a build when recomputed
scores drop; here it gates a launch instead.

## 7. Data model

| Entity | Fields that matter | Notes |
|---|---|---|
| `course` | id, title, term, policy, state (draft, launched, archived) | Policy holds hint mode, blackout windows, thresholds |
| `source` | id, course_id, title, kind, checksum, visible_from, visible_until | A file the instructor uploaded |
| `unit` | id, source_id, ordinal, label, text, media_ref | A slide, page or transcript span. The citation target |
| `chunk` | id, unit_id, text, tokens | Retrieval target, always resolvable to one unit |
| `exam_item` | id, course_id, question, expected_answer, expected_units, answerable, policy_tag | Written by the instructor |
| `exam_run` | id, course_id, config_hash, model, provenance, results, verdict | Same provenance stamp the harness already writes |
| `question` | id, course_id, session_hash, text, created_at | No student identity, ever |
| `answer` | id, question_id, text, citations, supported, refused, latency_ms, cost_usd | One row per answer served |
| `verified_answer` | id, course_id, question, answer, citations, approved_by, approved_at | Instructor-approved, preferred over generation |
| `feedback` | id, answer_id, rating, comment | The student's thumbs and optional note |

SQLite through the pilot. Postgres when a second course joins, because two courses mean
concurrent writes and a real migration path. Vectors stay in Chroma until a course
exceeds roughly 100k chunks, then move to pgvector or Qdrant behind the existing store
interface.

## 8. API surface

Student: `POST /ask`, `GET /unit/{id}` (rendered source at that spot), `POST /feedback`.

Instructor: `POST /courses`, `POST /sources` (upload), `DELETE /sources/{id}`,
`PUT /policy`, `POST /exam-items`, `POST /exam-runs`, `GET /exam-runs/{id}` (scorecard),
`POST /verified-answers`, `GET /digest`, `POST /launch`, `DELETE /courses/{id}` (hard
delete, everything).

Operator: the existing CLI plus `docintel exam run`, `docintel canary`, `docintel costs`.

## 9. Retrieval and citation design

- **Units are the citation currency.** A PDF page, a PowerPoint slide, a transcript span
  of about 60 seconds, a heading section for text files. Every chunk resolves to exactly
  one unit, so a citation always names something a student can open.
- **Chunking** stays inside unit boundaries. The chunk sweep in the repo found 1024
  tokens best for answers and 512 best for citation precision; with units carrying the
  citation, the larger window is the better default here, and the exam decides.
- **Metadata** on each chunk: course, source, unit ordinal, unit label, visibility
  window. Retrieval filters on visibility before scoring, so material that is not
  released yet cannot leak through an answer.
- **The parser** for citations is the tolerant one added on 2026-09-22, extended from
  `[p.12]` to `[slide 14]`, `[p.3]` and `[12:40]`.

## 10. Policy and safety

| Risk | Handling |
|---|---|
| Homework extraction | Blackout windows per assignment, hints-only mode seeded with the instructor's own solutions, and policy traps in the exam that must fail closed |
| Prompt injection inside course material | Context is data, never instructions. The existing injection probes extend to uploaded files and run in the exam |
| Wrong answer during exam week | Support gate, verified answers preferred, one-click flag from any answer, instructor override, and a kill switch that puts the course back in draft |
| Cost blowout | Per-course daily spend cap, per-session rate limit, semantic cache, and a hard stop that degrades to "ask your instructor" rather than a surprise bill |
| Bad materials | Ingest reports coverage: pages with no extractable text, slides that are images only. The instructor sees this before launch |

## 11. Privacy

No accounts for students in v1. A rotating session hash groups one conversation and
expires. Questions and answers are stored; names, emails and student IDs are not
collected at all, which keeps the FERPA question small rather than solved by promises.
The weekly digest only reports a topic when at least five distinct sessions asked about
it. The instructor can export or delete the whole course in one action. Uploads are
never used to train a model, and the local-model switch already in the repo is the
fallback for a course that cannot send material to a vendor.

## 12. Accessibility

WCAG 2.1 AA as the floor on the student surface: labeled controls, a heading per answer,
a polite live region that announces "answer ready" once rather than streaming tokens to
a screen reader, focus moved into a citation when it opens and returned when it closes,
24px targets, and readable contrast in both themes. Phone first, because a meaningful
share of students reach the internet mainly by phone.

## 13. Performance, capacity and cost

Sizing from a real class: 40 students, a 48-hour rush before an exam, 300 to 600
questions, maybe 20 at once at the peak.

| Scale | Shape | What changes |
|---|---|---|
| One course, 40 students | One process, SQLite, Chroma on disk, one API key | Nothing. This is the pilot |
| Five courses, 500 students | Postgres, a job queue for ingestion, semantic cache, per-course spend caps | Add the queue and the cache, split ingest from serving |
| A department, 5,000 students | Managed Postgres plus a vector service, horizontal API workers, per-course isolation, SSO and LTI | Auth and tenancy become real work; the core path does not change |

Cost per question is dominated by generation. At the CS50 figure of roughly $1.50 per
student per year, a 40-student pilot is tens of dollars. The cache and the verified
answer bank cut the exam-week rush, which is the expensive part, and the effect is worth
measuring rather than assuming.

## 14. Observability and operations

Every answer carries the existing span trace: retrieve, generate, check, with tokens and
cost. Daily rollup of questions, refusals, support rate, p95 latency and spend. Alerts
that matter: refusal rate spiking (materials missing or the gate mis-calibrated),
support rate dropping (the model or prompt changed), spend cap reached, ingestion
failures. A runbook with four entries: roll back to the last good prompt, re-index a
source, flip the course to draft, rotate the key.

## 15. Testing

1. Unit tests on the pure parts, which the repo already has at 64.
2. The instructor's exam runs in CI on every change, and a failure blocks a launch.
3. A canary set of 20 real questions from the previous week, re-run after any model or
   material change, reported as a diff of verdicts rather than a single number.
4. One load test before exam week at three times the expected peak.
5. Repeated runs to keep the noise floor honest, since the harness already showed that
   answers vary between runs at temperature 0 even when verdicts do not.

## 16. Milestones

Dates assume evenings and weekends alongside everything else, and each milestone ends
with something demonstrable.

| # | By | Deliverable | Exit criteria |
|---|---|---|---|
| M0 | Sep 29 | Decision, name, repo restructured, this design committed | A professor conversation is scheduled |
| M1 | Oct 13 | Units, slide and transcript ingest, citations that open the source, student page | Demo answers questions about a public course with working citations |
| M2 | Oct 27 | Exam runner, scorecard, refusal calibration, policy modes | A scorecard exists for a real question set, and the gate blocks a bad launch |
| M3 | Nov 10 | Instructor console, verified answers, anonymous logging, weekly digest | An instructor can run the whole loop without Michael at the keyboard |
| M4 | Nov 24 | Accessibility pass, rate limits, spend cap, load test, runbook | Audit passes; load test at 3x peak holds p95 under 6 s |
| M5 | Dec, finals | Pilot in one course | G7 met or honestly missed, with the numbers written down |
| M6 | Spring 2027 | Full semester, open-source release, paper draft | Another instructor runs it without help |

## 17. Where this goes after the pilot

1. **One course at Olin**, measured. This is M5 and it is what makes the project real.
2. **Any instructor, self-hosted.** Open source with a one-command install and LTI 1.3
   so it lands in Canvas. This is the version that matches what Michael described:
   professors keeping their own knowledge where students can reach it.
3. **The same engine over a library's collection.** Needham's 149 digitized town reports
   are public and already carry per-page text. The units change from slides to scanned
   pages and nothing else does, which is the cleanest proof that the design generalizes.
4. **A paper** on validating a course assistant before deployment, which is the gap the
   September research found in both the products and the literature.

## 18. Open decisions

1. The name. Footnote is the placeholder.
2. Which course, which instructor, and therefore which materials and what policy.
3. Model and provider for generation and judging, and who pays for the pilot.
4. Whether the pilot is a study. If yes, the IRB protocol goes in before any data is
   collected: internal Olin review, then Brandeis, with CITI training first.
5. Whether the FinanceBench evaluation work continues in parallel or is shelved.
