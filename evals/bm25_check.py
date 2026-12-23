"""Replay the BM25 retrieval row of the leaderboard for real, with no API key.

Dense and hybrid retrieval need OpenAI embeddings, but BM25 is pure keyword
scoring. So CI can rebuild the whole BM25 path from the public source documents
(download, ingest, chunk, index, retrieve top-5 for all 35 questions) and check
that the retrieval metrics still match the BM25 row of the committed
``leaderboard.json``. A change to ingestion, chunking, tokenisation or the BM25
retriever that hurts retrieval fails the build.

Steps:
  1. ``--fetch`` downloads any missing document from ``source_url`` in
     ``corpus.jsonl`` and checks it against the SHA-256 pin in ``corpus.sha256``
     (so a changed upstream file is reported, not silently scored).
  2. Each document is ingested and chunked exactly as the eval does (512/64).
  3. ``BM25Retriever.from_chunks`` builds the same index the service uses.
  4. Retrieval metrics are scored with ``harness.retrieval_metrics``.

Usage:
    uv run python evals/bm25_check.py --fetch           # download, then check
    uv run python evals/bm25_check.py --fetch --write   # also rewrite results/bm25_offline.json

SEC asks automated clients to send a User-Agent with contact details. Set
``SEC_USER_AGENT`` (also read from .env) to "Name email"; a generic one is used
otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))

from harness import (  # noqa: E402
    CORPUS,
    DATASET,
    REPO_ROOT,
    RESULTS_DIR,
    _mean,
    _pct,
    read_jsonl,
    retrieval_metrics,
)

from docintel.chunk import chunk_pages  # noqa: E402
from docintel.config import settings  # noqa: E402
from docintel.ingest import load_document  # noqa: E402
from docintel.retrievers import BM25Retriever  # noqa: E402

PINS = EVAL_DIR / "corpus.sha256"
OUT = RESULTS_DIR / "bm25_offline.json"
METRICS = ("retrieval_hit_rate_pct", "recall_at_k", "precision_at_k", "mrr", "ndcg_at_k")
TOP_K = 5


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pins() -> dict[str, str]:
    out = {}
    for line in PINS.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            digest, rel = line.split(maxsplit=1)
            out[rel.strip()] = digest
    return out


def fetch(corpus: list[dict]) -> None:
    # An unset GitHub Actions variable arrives as an empty string, so fall
    # through on any falsy value rather than relying on .get's default.
    agent = (
        settings.sec_user_agent
        or os.environ.get("SEC_USER_AGENT")
        or "docintel-eval research-bot admin@example.com"
    )
    for doc in corpus:
        path = REPO_ROOT / doc["local_path"]
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(doc["source_url"], headers={"User-Agent": agent})
        with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 (pinned URLs)
            path.write_bytes(resp.read())
        print(f"fetched {doc['doc_id']} ({path.stat().st_size} bytes)")


def summarize_retrieval(rows: list[dict]) -> dict:
    rm = [r for r in rows if r]
    return {
        "retrieval_hit_rate_pct": _pct([1.0 if m["hit"] else 0.0 for m in rm]),
        "recall_at_k": round(_mean([m["recall_at_k"] for m in rm]), 3),
        "precision_at_k": round(_mean([m["precision_at_k"] for m in rm]), 3),
        "mrr": round(_mean([m["mrr"] for m in rm]), 3),
        "ndcg_at_k": round(_mean([m["ndcg_at_k"] for m in rm]), 3),
        "n_scored": len(rm),
        "hits": sum(1 for m in rm if m["hit"]),
    }


def replay(corpus: list[dict], questions: list[dict]) -> tuple[dict, list[str]]:
    problems: list[str] = []
    pinned = pins()
    latest = json.loads((RESULTS_DIR / "latest.json").read_text(encoding="utf-8"))
    chunks_committed = {d["doc_id"]: d["chunks"] for d in latest["documents"]}

    per_doc, all_metrics, per_question = {}, [], []
    for doc in corpus:
        path = REPO_ROOT / doc["local_path"]
        if not path.exists():
            raise SystemExit(f"missing {doc['local_path']}; run with --fetch")
        digest = _sha256(path)
        if pinned.get(doc["local_path"]) != digest:
            problems.append(f"{doc['doc_id']}: sha256 {digest[:12]} does not match the pin")
        pages = load_document(str(path))
        chunks = chunk_pages(pages)
        if len(pages) != doc["pages"]:
            problems.append(f"{doc['doc_id']}: {len(pages)} pages, corpus says {doc['pages']}")
        if len(chunks) != chunks_committed[doc["doc_id"]]:
            problems.append(f"{doc['doc_id']}: {len(chunks)} chunks, committed run had "
                            f"{chunks_committed[doc['doc_id']]}")
        retriever = BM25Retriever.from_chunks(
            [c.text for c in chunks], [{"page_number": c.page_number} for c in chunks]
        )
        doc_metrics = []
        for q in (q for q in questions if q["doc_id"] == doc["doc_id"]):
            hits = retriever.retrieve(q["question"], TOP_K)
            pages_out = [h["metadata"]["page_number"] for h in hits]
            m = retrieval_metrics(q.get("gold_pages", []), pages_out)
            doc_metrics.append(m)
            per_question.append({"id": q["id"], "retrieved_pages": pages_out,
                                 "hit": (m["hit"] if m else None)})
        all_metrics += doc_metrics
        per_doc[doc["doc_id"]] = {"pages": len(pages), "chunks": len(chunks),
                                  **summarize_retrieval(doc_metrics)}

    overall = summarize_retrieval(all_metrics)
    board = json.loads((RESULTS_DIR / "leaderboard.json").read_text(encoding="utf-8"))
    committed = next(r for r in board["runs"] if r["label"] == "bm25")
    for key in METRICS:
        old, new = committed["overall"][key], overall[key]
        if new < old:
            problems.append(f"bm25 {key}: leaderboard {old}, replay {new}  REGRESSION")
        elif new > old:
            problems.append(f"bm25 {key}: leaderboard {old}, replay {new}  STALE "
                            "(rerun the sweep and commit)")
    report = {
        "_comment": "Written by evals/bm25_check.py --write. BM25 retrieval rebuilt from the "
                    "source documents with no API calls.",
        "top_k": TOP_K,
        "leaderboard_stamp": board["stamp"],
        "leaderboard_bm25": {k: committed["overall"][k] for k in METRICS},
        "replay_overall": overall,
        "replay_per_document": per_doc,
        "per_question": per_question,
    }
    return report, problems


def main() -> int:
    p = argparse.ArgumentParser(description="Replay BM25 retrieval offline.")
    p.add_argument("--fetch", action="store_true", help="download missing source documents")
    p.add_argument("--write", action="store_true", help="rewrite results/bm25_offline.json")
    args = p.parse_args()

    corpus, questions = read_jsonl(CORPUS), read_jsonl(DATASET)
    if args.fetch:
        fetch(corpus)
    report, problems = replay(corpus, questions)
    text = json.dumps(report, indent=2) + "\n"
    if args.write:
        OUT.write_text(text, encoding="utf-8")
        print(f"wrote {OUT.relative_to(REPO_ROOT)}")
    elif not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
        problems.append(f"{OUT.name} is out of date (rerun with --write and commit)")

    o = report["replay_overall"]
    print(f"BM25 replay, top-{TOP_K}, {o['n_scored']} answerable questions:")
    print(f"  hit rate {o['retrieval_hit_rate_pct']}% ({o['hits']}/{o['n_scored']})  "
          f"recall@5 {o['recall_at_k']}  MRR {o['mrr']}  nDCG@5 {o['ndcg_at_k']}")
    print(f"  leaderboard row: {report['leaderboard_bm25']}")
    if problems:
        print(f"\nBM25 REPLAY FAILED ({len(problems)}):")
        for prob in problems:
            print(f"  - {prob}")
        return 1
    print("\nBM25 REPLAY PASSED: retrieval rebuilt from source matches the leaderboard row.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
