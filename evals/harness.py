"""Config-driven evaluation core shared by the single-run and sweep CLIs.

A ``RunConfig`` captures every knob that affects a run (retrieval strategy,
rerank, top-k, models). ``run_corpus`` evaluates the whole corpus under one
config and returns a structured payload. Because the ablation sweep runs many
configs, two things keep it affordable:

  - the **baseline** (no-retrieval) answer for a question is config-independent,
    so it is computed once and cached across configs;
  - the **index** is reused across query-side configs (top-k, strategy, rerank),
    since those do not change how the document was chunked or embedded.
"""

from __future__ import annotations

import hashlib
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import tiktoken

from docintel.chunk import DEFAULT_CHUNK_TOKENS, DEFAULT_OVERLAP_TOKENS
from docintel.config import settings
from docintel.generate import (
    generate_answer_with_usage,
    generate_baseline_with_usage,
    parse_citations,
)
from docintel.pipeline import index_document
from docintel.retrievers import build_retriever
from docintel.store import collection_count, describe

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
from judge import SCORE, judge_answer, judge_faithfulness  # noqa: E402
from stats import ci_pct  # noqa: E402

CORPUS = EVAL_DIR / "corpus.jsonl"
DATASET = EVAL_DIR / "dataset.jsonl"
RESULTS_DIR = EVAL_DIR / "results"
REPO_ROOT = EVAL_DIR.parent
_ENCODER = tiktoken.get_encoding("cl100k_base")

PRICING = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "text-embedding-3-large": {"input": 0.13, "output": 0.0},
    "text-embedding-3-small": {"input": 0.02, "output": 0.0},
}

# Caches so a multi-config sweep does not recompute config-independent work.
_BASELINE: dict[str, tuple[str, dict]] = {}
_BASELINE_VERDICT: dict[tuple[str, str], dict] = {}


@dataclass
class RunConfig:
    label: str = "dense"
    strategy: str = "dense"  # dense | bm25 | hybrid
    rerank: bool = False
    top_k: int = 5
    fetch_k: int = 15
    pool: int = 20
    faithfulness: bool = False
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "strategy": self.strategy,
            "rerank": self.rerank,
            "top_k": self.top_k,
            "chunk_tokens": self.chunk_tokens,
            "overlap_tokens": self.overlap_tokens,
            "generation_model": settings.generation_model,
            "embedding_model": settings.embedding_model,
            "judge_model": settings.judge_model,
        }


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def provenance() -> dict:
    """Reproducibility fingerprint: code + data versions for this run."""
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip())
    except Exception:
        sha, dirty = "unknown", False
    return {
        "git_sha": sha + ("-dirty" if dirty else ""),
        "dataset_sha": _sha(DATASET),
        "corpus_sha": _sha(CORPUS),
    }


def read_jsonl(path: Path) -> list[dict]:
    return [
        __import__("json").loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _cost(model: str, p_tok: int, c_tok: int) -> float:
    price = PRICING.get(model)
    if not price:
        return 0.0
    return p_tok / 1_000_000 * price["input"] + c_tok / 1_000_000 * price["output"]


def index_collection(doc: dict, cfg: RunConfig) -> str:
    """Vector collection for a (document, chunking) pair.

    The default 512/64 chunking reuses the document's pre-built collection; any
    other chunking gets its own, so the chunk-size ablation never collides.
    """
    if (cfg.chunk_tokens, cfg.overlap_tokens) == (DEFAULT_CHUNK_TOKENS, DEFAULT_OVERLAP_TOKENS):
        return doc["collection"]
    return f"{doc['collection']}__c{cfg.chunk_tokens}o{cfg.overlap_tokens}"


def ensure_indexed(doc: dict, cfg: RunConfig, reindex: bool = False) -> tuple[int, str]:
    collection = index_collection(doc, cfg)
    # A suffixed collection exists only because the sweep asked for a chunking
    # other than the default, which is exactly what makes it an experiment index.
    is_experiment = collection != doc["collection"]
    existing = collection_count(collection)
    if existing and not reindex:
        # Cheap and idempotent, so it also backfills collections built before
        # they recorded what they hold.
        describe(collection, title=doc["title"], experiment=is_experiment)
        return existing, collection
    path = REPO_ROOT / doc["local_path"]
    if not path.exists():
        raise FileNotFoundError(f"{doc['doc_id']}: missing document at {path}")
    n = index_document(
        str(path), collection=collection,
        chunk_tokens=cfg.chunk_tokens, overlap_tokens=cfg.overlap_tokens,
        title=doc["title"], experiment=is_experiment,
    )
    return n, collection


# --- retrieval quality metrics ---------------------------------------------


def retrieval_metrics(gold: list[int], retrieved: list[int]) -> dict | None:
    """Recall@k, precision@k, MRR, nDCG@k for one query (None if no gold page)."""
    if not gold:
        return None
    gold_set = set(gold)
    rels = [1 if p in gold_set else 0 for p in retrieved]
    first = next((i + 1 for i, r in enumerate(rels) if r), 0)
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels))
    ideal = sum(1 / math.log2(i + 2) for i in range(sum(rels)))
    return {
        "hit": bool(first),
        "recall_at_k": len(gold_set & set(retrieved)) / len(gold_set),
        "precision_at_k": sum(rels) / len(retrieved) if retrieved else 0.0,
        "mrr": 1.0 / first if first else 0.0,
        "ndcg_at_k": (dcg / ideal) if ideal else 0.0,
    }


def cited_pages(answer: str) -> list[int]:
    # Same parser the service uses, so the UI and the eval agree on what was cited.
    return parse_citations(answer)


def citation_checks(
    cited: list[int], gold: list[int], retrieved: list[int]
) -> tuple[bool | None, bool | None]:
    """Score one answer's citations two ways, deliberately kept apart.

    - ``citation_correct``: does a citation match a curated gold page? This is a
      strict LOWER BOUND: when a fact appears in several places, a citation can
      be right yet not match the gold list. None when the question has no gold.
    - ``citation_supported``: is every cited page one the model was actually
      shown? This catches fabricated page numbers and needs no gold curation.
      None when the answer cites nothing.
    """
    citation_correct = (
        bool(set(cited) & set(gold)) if (gold and cited) else (None if not gold else False)
    )
    citation_supported = all(p in retrieved for p in cited) if cited else None
    return citation_correct, citation_supported


# --- per-item evaluation ----------------------------------------------------


def _baseline(item: dict) -> tuple[str, dict]:
    qid = item["id"]
    if qid not in _BASELINE:
        _BASELINE[qid] = generate_baseline_with_usage(item["question"])
    return _BASELINE[qid]


def _baseline_verdict(item: dict, answer: str) -> dict:
    key = (item["id"], settings.judge_model)
    if key not in _BASELINE_VERDICT:
        _BASELINE_VERDICT[key] = judge_answer(
            item["question"], item["expected_answer"], answer
        )
    return _BASELINE_VERDICT[key]


def evaluate_item(item: dict, collection: str, cfg: RunConfig) -> dict:
    question = item["question"]
    retriever = build_retriever(
        collection, strategy=cfg.strategy, rerank=cfg.rerank,
        pool=cfg.pool, fetch_k=cfg.fetch_k,
    )

    start = time.perf_counter()
    chunks = retriever.retrieve(question, cfg.top_k)
    rag_answer, rag_usage = generate_answer_with_usage(question, chunks)
    latency_s = time.perf_counter() - start

    retrieved_pages = [c["metadata"].get("page_number") for c in chunks]
    gold = item.get("gold_pages", [])
    rmetrics = retrieval_metrics(gold, retrieved_pages)

    cited = cited_pages(rag_answer)
    citation_correct, citation_supported = citation_checks(cited, gold, retrieved_pages)

    embed_tokens = len(_ENCODER.encode(question))
    rag_cost = _cost(
        settings.generation_model, rag_usage["prompt_tokens"], rag_usage["completion_tokens"]
    ) + _cost(settings.embedding_model, embed_tokens, 0)

    base_answer, base_usage = _baseline(item)
    rag_verdict = judge_answer(question, item["expected_answer"], rag_answer)
    base_verdict = _baseline_verdict(item, base_answer)

    row = {
        "id": item["id"],
        "doc_id": item["doc_id"],
        "question": question,
        "expected_answer": item["expected_answer"],
        "category": item.get("category", ""),
        "answerable": item.get("answerable", True),
        "gold_pages": gold,
        "retrieved_pages": retrieved_pages,
        "retrieval_hit": (rmetrics["hit"] if rmetrics else None),
        "retrieval_metrics": rmetrics,
        "cited_pages": cited,
        "citation_correct": citation_correct,
        "citation_supported": citation_supported,
        "rag_answer": rag_answer,
        "rag_verdict": rag_verdict["verdict"],
        "rag_reason": rag_verdict["reason"],
        "rag_score": SCORE[rag_verdict["verdict"]],
        "baseline_answer": base_answer,
        "baseline_verdict": base_verdict["verdict"],
        "baseline_score": SCORE[base_verdict["verdict"]],
        "latency_s": round(latency_s, 3),
        "rag_cost_usd": rag_cost,
    }
    if cfg.faithfulness:
        context = "\n\n".join(c["text"] for c in chunks)
        f = judge_faithfulness(rag_answer, context)
        row["faithfulness"] = f["faithfulness"]
        row["faithfulness_reason"] = f["reason"]
    return row


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _pct(xs: list[float]) -> float:
    return round(100 * _mean(xs), 1)


def summarize(rows: list[dict]) -> dict:
    latencies = [r["latency_s"] for r in rows]
    rm = [r["retrieval_metrics"] for r in rows if r["retrieval_metrics"]]
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    citeable = [r for r in rows if r["citation_correct"] is not None]
    supported = [r for r in rows if r.get("citation_supported") is not None]
    faiths = [r["faithfulness"] for r in rows if "faithfulness" in r]

    out = {
        "n_questions": len(rows),
        "retrieval_hit_rate_pct": _pct([1.0 if m["hit"] else 0.0 for m in rm]),
        "recall_at_k": round(_mean([m["recall_at_k"] for m in rm]), 3),
        "precision_at_k": round(_mean([m["precision_at_k"] for m in rm]), 3),
        "mrr": round(_mean([m["mrr"] for m in rm]), 3),
        "ndcg_at_k": round(_mean([m["ndcg_at_k"] for m in rm]), 3),
        "rag_accuracy_pct": _pct([r["rag_score"] for r in rows]),
        "rag_accuracy_ci95": ci_pct([r["rag_score"] for r in rows]),
        "retrieval_hit_ci95": ci_pct([1.0 if m["hit"] else 0.0 for m in rm]),
        "baseline_accuracy_pct": _pct([r["baseline_score"] for r in rows]),
        "citation_accuracy_pct": _pct([1.0 if r["citation_correct"] else 0.0 for r in citeable]),
        "citation_supported_pct": _pct(
            [1.0 if r["citation_supported"] else 0.0 for r in supported]
        ),
        "hallucination_rate_unanswerable_pct": _pct(
            [0.0 if r["rag_verdict"] == "correct" else 1.0 for r in unanswerable]
        ),
        "avg_latency_s": round(_mean(latencies), 3),
        "p95_latency_s": round(sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)], 3)
        if latencies else 0.0,
        "avg_cost_per_query_usd": round(_mean([r["rag_cost_usd"] for r in rows]), 6),
        "total_cost_usd": round(sum(r["rag_cost_usd"] for r in rows), 6),
        "n_answerable": len(answerable),
    }
    out["rag_lift_pts"] = round(out["rag_accuracy_pct"] - out["baseline_accuracy_pct"], 1)
    if faiths:
        out["faithfulness_avg"] = round(_mean(faiths), 3)
    return out


def run_corpus(cfg: RunConfig, doc_ids: list[str] | None = None,
               reindex: bool = False, verbose: bool = True) -> dict:
    corpus = {d["doc_id"]: d for d in read_jsonl(CORPUS)}
    questions = read_jsonl(DATASET)
    doc_ids = doc_ids or list(corpus)

    documents, all_rows = [], []
    for doc_id in doc_ids:
        doc = corpus[doc_id]
        n_chunks, collection = ensure_indexed(doc, cfg, reindex)
        doc_qs = [q for q in questions if q["doc_id"] == doc_id]
        if verbose:
            print(f"\n[{cfg.label}] {doc_id}: {n_chunks} chunks, {len(doc_qs)} questions")
        rows = []
        for i, item in enumerate(doc_qs, 1):
            row = evaluate_item(item, collection, cfg)
            rows.append(row)
            if verbose:
                hit = "—" if row["retrieval_hit"] is None else ("hit" if row["retrieval_hit"] else "MISS")
                print(f"  [{i}/{len(doc_qs)}] {row['id']:>7} retr={hit:>4} "
                      f"rag={row['rag_verdict']:<9} base={row['baseline_verdict']:<9} {row['latency_s']}s")
        all_rows += rows
        documents.append({
            "doc_id": doc_id, "title": doc["title"], "doc_type": doc["doc_type"],
            "content_profile": doc["content_profile"], "pages": doc["pages"],
            "chunks": n_chunks, "summary": summarize(rows), "results": rows,
        })
    return {
        "config": cfg.as_dict(),
        "provenance": provenance(),
        "overall": summarize(all_rows),
        "documents": documents,
    }
