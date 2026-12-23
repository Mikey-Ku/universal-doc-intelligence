"""Pluggable retrieval strategies.

The pipeline started dense-only. This module makes retrieval a swappable
component so the evaluation harness can measure strategies against each other:

  - ``DenseRetriever``   — embedding similarity (the original behaviour)
  - ``BM25Retriever``    — sparse keyword matching (catches exact terms/needles)
  - ``HybridRetriever``  — dense + sparse fused with Reciprocal Rank Fusion
  - ``RerankRetriever``  — fetch a wide pool, then reorder with a cross-encoder
                           / LLM reranker

Every retriever returns the same hit shape the generator already expects:
``{"text": str, "metadata": {...}, "score": float}``.
"""

from __future__ import annotations

import json
import re
from typing import Protocol

from rank_bm25 import BM25Okapi

from .config import settings
from .embed import embed_texts
from .store import all_chunks
from .store import query as store_query

_WORD = re.compile(r"[a-z0-9]+")


def _tok(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _key(hit: dict) -> str:
    """Stable identity for a chunk (chunk texts are unique in the corpus)."""
    return hit["text"]


class Retriever(Protocol):
    def retrieve(self, question: str, top_k: int) -> list[dict]: ...


class DenseRetriever:
    """Embedding-similarity retrieval over a Chroma collection."""

    def __init__(self, collection: str | None = None) -> None:
        self.collection = collection

    def retrieve(self, question: str, top_k: int) -> list[dict]:
        qv = embed_texts([question])[0]
        hits = store_query(qv, top_k=top_k, collection=self.collection)
        for h in hits:
            # smaller cosine distance = more similar -> higher score
            h["score"] = 1.0 - float(h.get("distance", 0.0))
        return hits


_BM25_CACHE: dict[str | None, tuple[BM25Okapi, list[str], list[dict]]] = {}


class BM25Retriever:
    """Sparse keyword retrieval (BM25) over the same chunks.

    Complements dense retrieval: exact terms like ``21M`` or ``MIPS`` that dense
    embeddings blur are exactly what BM25 matches.
    """

    def __init__(self, collection: str | None = None) -> None:
        self.collection = collection
        if collection not in _BM25_CACHE:
            docs, metas = all_chunks(collection)
            index = BM25Okapi([_tok(d) for d in docs]) if docs else None
            _BM25_CACHE[collection] = (index, docs, metas)
        self.index, self.docs, self.metas = _BM25_CACHE[collection]

    @classmethod
    def from_chunks(cls, docs: list[str], metas: list[dict]) -> BM25Retriever:
        """Build the index straight from chunk texts, with no vector store.

        BM25 needs no embeddings, so this path runs fully offline. The CI
        retrieval replay (``evals/bm25_check.py``) uses it to rebuild the
        keyword index from the source documents and re-score the BM25 row of
        the leaderboard without any API key.
        """
        self = cls.__new__(cls)
        self.collection = None
        self.index = BM25Okapi([_tok(d) for d in docs]) if docs else None
        self.docs, self.metas = docs, metas
        return self

    def retrieve(self, question: str, top_k: int) -> list[dict]:
        if not self.index:
            return []
        scores = self.index.get_scores(_tok(question))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [
            {"text": self.docs[i], "metadata": self.metas[i], "score": float(scores[i])}
            for i in order[:top_k]
        ]


class HybridRetriever:
    """Dense + sparse fused with Reciprocal Rank Fusion (RRF).

    RRF combines rank positions (not raw scores), so dense-cosine and BM25 scores
    never have to be normalised onto a common scale.
    """

    def __init__(
        self,
        dense: Retriever,
        sparse: Retriever,
        rrf_k: int = 60,
        pool: int = 20,
    ) -> None:
        self.dense = dense
        self.sparse = sparse
        self.rrf_k = rrf_k
        self.pool = pool

    def retrieve(self, question: str, top_k: int) -> list[dict]:
        dense_hits = self.dense.retrieve(question, self.pool)
        sparse_hits = self.sparse.retrieve(question, self.pool)
        fused: dict[str, dict] = {}
        for hits in (dense_hits, sparse_hits):
            for rank, hit in enumerate(hits):
                k = _key(hit)
                entry = fused.setdefault(k, {"hit": hit, "rrf": 0.0})
                entry["rrf"] += 1.0 / (self.rrf_k + rank + 1)
        ranked = sorted(fused.values(), key=lambda e: e["rrf"], reverse=True)
        out = []
        for e in ranked[:top_k]:
            h = dict(e["hit"])
            h["score"] = e["rrf"]
            out.append(h)
        return out


class LLMReranker:
    """Listwise reranker using the chat model (no extra API key required)."""

    def rerank(self, question: str, candidates: list[dict]) -> list[dict]:
        if len(candidates) <= 1:
            return candidates
        from .generate import _get_client  # local import to avoid cycle

        listing = "\n\n".join(
            f"[{i}] {c['text'][:500]}" for i, c in enumerate(candidates)
        )
        prompt = (
            "Rank the passages by how well they help answer the question. "
            "Return JSON only: {\"ranking\": [passage_indices_best_first]}.\n\n"
            f"Question: {question}\n\nPassages:\n{listing}"
        )
        try:
            resp = _get_client().chat.completions.create(
                model=settings.generation_model,
                max_tokens=200,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[{"role": "user", "content": prompt}],
            )
            order = json.loads(resp.choices[0].message.content or "{}").get("ranking", [])
            seen, ranked = set(), []
            for i in order:
                if isinstance(i, int) and 0 <= i < len(candidates) and i not in seen:
                    ranked.append(candidates[i])
                    seen.add(i)
            for i, c in enumerate(candidates):  # append any the model dropped
                if i not in seen:
                    ranked.append(c)
            return ranked
        except Exception:
            return candidates


class CohereReranker:
    """Cross-encoder reranker via Cohere (used when a Cohere key is configured)."""

    def __init__(self) -> None:
        import cohere

        self.client = cohere.Client(settings.cohere_api_key)

    def rerank(self, question: str, candidates: list[dict]) -> list[dict]:
        if len(candidates) <= 1:
            return candidates
        res = self.client.rerank(
            query=question,
            documents=[c["text"] for c in candidates],
            model="rerank-english-v3.0",
            top_n=len(candidates),
        )
        return [candidates[r.index] for r in res.results]


def default_reranker():
    """Cohere if a key is set, otherwise the keyless LLM reranker."""
    if settings.cohere_api_key:
        try:
            return CohereReranker()
        except Exception:
            pass
    return LLMReranker()


class RerankRetriever:
    """Fetch a wide candidate pool from a base retriever, then reorder it."""

    def __init__(self, base: Retriever, reranker=None, fetch_k: int = 15) -> None:
        self.base = base
        self.reranker = reranker or default_reranker()
        self.fetch_k = fetch_k

    def retrieve(self, question: str, top_k: int) -> list[dict]:
        candidates = self.base.retrieve(question, self.fetch_k)
        ranked = self.reranker.rerank(question, candidates)
        return ranked[:top_k]


def build_retriever(
    collection: str | None = None,
    strategy: str = "dense",
    rerank: bool = False,
    rrf_k: int = 60,
    pool: int = 20,
    fetch_k: int = 15,
) -> Retriever:
    """Construct a retriever from a strategy name (used by the ablation harness)."""
    if strategy == "dense":
        base: Retriever = DenseRetriever(collection)
    elif strategy == "bm25":
        base = BM25Retriever(collection)
    elif strategy == "hybrid":
        base = HybridRetriever(
            DenseRetriever(collection), BM25Retriever(collection), rrf_k, pool
        )
    else:
        raise ValueError(f"unknown retriever strategy: {strategy}")
    if rerank:
        base = RerankRetriever(base, fetch_k=fetch_k)
    return base
