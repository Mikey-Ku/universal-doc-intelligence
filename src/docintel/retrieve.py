"""Stage 5 — retrieve: question -> top-k relevant chunks.

The original dense-only path: embed the question, then query Chroma for the nearest
stored chunk vectors. The CLI, API and eval harness now go through
``retrievers.build_retriever`` (hybrid by default); this function is kept as the
minimal dense example.
"""

from __future__ import annotations

from .embed import embed_texts
from .store import query


def retrieve(
    question: str, top_k: int = 5, collection: str | None = None
) -> list[dict]:
    """Embed the question and return the top_k chunks from the vector store.

    ``collection`` restricts retrieval to a single document's collection, which
    the eval harness uses to score each document in isolation.
    """
    query_vector = embed_texts([question])[0]
    return query(query_vector, top_k=top_k, collection=collection)
