"""Stage 5 — retrieve: question -> top-k relevant chunks.

Current retrieval is dense-only: embed the question, then query Chroma for the nearest
stored chunk vectors. Hybrid retrieval and reranking can be added behind this interface.
"""

from __future__ import annotations

from .embed import embed_texts
from .store import query


def retrieve(question: str, top_k: int = 5) -> list[dict]:
    """Embed the question and return the top_k chunks from the vector store."""
    query_vector = embed_texts([question])[0]
    return query(query_vector, top_k=top_k)
