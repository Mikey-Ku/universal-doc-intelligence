"""Query service — the traced retrieve→generate path behind the API.

Returns a structured result (answer, citations, the retrieved chunks, latency,
token cost, and a span trace) rather than a bare string, so the API and UI can
show *why* an answer was produced, not just the answer.
"""

from __future__ import annotations

import re

from .config import settings
from .generate import generate_answer_with_usage
from .retrievers import build_retriever
from .tracing import Trace

_CITE = re.compile(r"\[p\.?\s*(\d+)\]")

_PRICE = {  # USD per 1M tokens
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}


def _cost(model: str, p_tok: int, c_tok: int) -> float:
    inp, out = _PRICE.get(model, (0.0, 0.0))
    return p_tok / 1_000_000 * inp + c_tok / 1_000_000 * out


def answer_query(
    question: str,
    collection: str | None = None,
    strategy: str = "hybrid",
    rerank: bool = False,
    top_k: int = 5,
) -> dict:
    """Run one traced query and return a structured result."""
    trace = Trace()
    with trace.span("rag.query", question=question, collection=collection,
                    strategy=strategy, rerank=rerank, top_k=top_k):
        with trace.span("retrieve", strategy=strategy, rerank=rerank) as rs:
            retriever = build_retriever(collection, strategy=strategy, rerank=rerank)
            chunks = retriever.retrieve(question, top_k)
            trace.set(rs, hits=len(chunks),
                      pages=[c["metadata"].get("page_number") for c in chunks])
        with trace.span("generate", model=settings.generation_model) as gs:
            answer, usage = generate_answer_with_usage(question, chunks)
            trace.set(gs, prompt_tokens=usage["prompt_tokens"],
                      completion_tokens=usage["completion_tokens"])

    cost = _cost(settings.generation_model, usage["prompt_tokens"], usage["completion_tokens"])
    return {
        "question": question,
        "answer": answer,
        "citations": [int(m) for m in _CITE.findall(answer)],
        "chunks": [
            {
                "page": c["metadata"].get("page_number"),
                "section": c["metadata"].get("section") or "",
                "score": round(float(c.get("score", 0.0)), 4),
                "text": c["text"][:600],
            }
            for c in chunks
        ],
        "latency_ms": trace.total_ms(),
        "cost_usd": round(cost, 6),
        "usage": usage,
        "trace": trace.spans,
    }
