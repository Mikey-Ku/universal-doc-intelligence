# Evaluation Harness

This is where accuracy claims get earned. Every number in the project's public
copy should trace back to a run of this harness.

## What it measures

For each question the harness runs the RAG pipeline **and** a no-retrieval
baseline (the same model answering from memory), then scores both with an LLM
judge. Four metrics:

| Metric | What it tells you |
|---|---|
| **Retrieval hit rate** | Did the top-k retrieved chunks include a page that actually contains the answer? Isolates the retriever from the generator. |
| **Answer score (RAG)** | Judge verdict on the generated answer, scored `correct` = 1, `partial` = 0.5, `incorrect` = 0 and averaged. The strict share (only `correct`) is reported next to it in `results/offline_check.json`. |
| **Baseline accuracy** | Same questions, no retrieval. The gap (**lift**) is what retrieval is actually worth. |
| **Latency & cost** | Wall-clock per query and measured API token cost. |

Unanswerable questions (e.g. `q12`) test *grounding*: the correct behavior is to
decline, so a confident fabricated answer is scored `incorrect`.

## Running it

```bash
# 1. index the document (once)
uv run python -m docintel.pipeline --index data/raw/apple-10k.pdf

# 2. run the harness
uv run python evals/run_eval.py            # full dataset
uv run python evals/run_eval.py --limit 3  # quick smoke run
uv run python evals/run_eval.py --top-k 8  # sweep retrieval depth
```

Results are written to `evals/results/`: a full `run-<timestamp>.json` (every
answer, verdict, and reason), `latest.json` (the same payload; the committed copy
is the run every published number comes from) and a human-readable `latest.md`.

## Checks that need no API key (CI runs these on every push)

```bash
uv run python evals/offline_gate.py         # rebuild every score from the stored rows of latest.json
uv run python evals/bm25_check.py --fetch   # rebuild BM25 retrieval from the 4 source documents
```

`offline_gate.py` throws away the committed summary and recomputes it from the
stored answers, retrieved pages and judge verdicts with the current code
(citation parser, retrieval metrics, scoring, bootstrap CIs). It fails if any
number comes out lower than the committed one, if a number breaks
`thresholds.json`, or if `leaderboard.md` no longer matches `leaderboard.json`.
`bm25_check.py` downloads the documents (pinned by SHA-256 in `corpus.sha256`),
re-chunks and re-indexes them, and re-scores BM25 retrieval on all 35 questions;
it reproduces the leaderboard's BM25 row exactly.

Neither re-asks the model. A change that makes generated answers or dense
retrieval worse is only caught by the live run, `regression_gate.py --run`
(paid OpenAI calls), which `.github/workflows/live-eval.yml` runs when started by
hand with an `OPENAI_API_KEY` secret.

## The dataset (`dataset.jsonl`)

One JSON object per line:

```json
{"id": "q01", "question": "...", "expected_answer": "...",
 "gold_pages": [31, 25], "category": "financials", "answerable": true}
```

- `gold_pages`: pages that genuinely contain the answer; retrieval scores a hit
  if any appears in the top-k. Every value in the seed set was verified against
  the extracted page text, not recalled from memory.
- `answerable: false`: no gold page; the question exists to test that the system
  declines instead of fabricating.

### Ownership / scope

The 35 questions here are a **verified seed set** to prove the harness end-to-end.
The evaluation question set is owned and expanded by Michael. Grow this file to
the full set before any headline accuracy number is published, and keep every
`expected_answer` / `gold_pages` checked against the source document.

## Cost model

Costs use configured OpenAI list prices (`PRICING` in `run_eval.py`) applied to
**measured** token usage from each API response, plus the query-embedding tokens
per retrieval. Update `PRICING` if the models or prices change.
