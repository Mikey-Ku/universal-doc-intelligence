"""Stage 5 — retrieve: question -> top-k relevant chunks.

Foundation stage for v0 (dense-only). Hybrid search (BM25) + Cohere reranking
arrive in weeks 3-4 and will slot in behind this same interface.
"""

from __future__ import annotations

from .embed import embed_texts
from .store import query


def retrieve(question: str, top_k: int = 5) -> list[dict]:
    """Embed the question and return the top_k chunks from the vector store."""
    query_vector = embed_texts([question])[0]
    return query(query_vector, top_k=top_k)
