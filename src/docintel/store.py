"""Stage 4 — store: chunks + vectors -> Chroma collection (dev vector store).

Foundation stage. Uses a persistent local Chroma client so the index survives
between runs. Swapped for Qdrant in the production phase (weeks 9-10).
"""

from __future__ import annotations

import chromadb

from .chunk import Chunk
from .config import settings


def _collection():
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    return client.get_or_create_collection(
        name=settings.collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def upsert(chunks: list[Chunk], vectors: list[list[float]]) -> None:
    """Insert/update chunks and their embeddings into the collection."""
    if len(chunks) != len(vectors):
        raise ValueError("chunks and vectors must be the same length")
    col = _collection()
    col.upsert(
        ids=[c.chunk_id for c in chunks],
        embeddings=vectors,
        documents=[c.text for c in chunks],
        metadatas=[{"doc_id": c.doc_id, "page_number": c.page_number} for c in chunks],
    )


def query(query_vector: list[float], top_k: int = 5) -> list[dict]:
    """Return the top_k most similar chunks for a query embedding."""
    col = _collection()
    res = col.query(query_embeddings=[query_vector], n_results=top_k)
    hits: list[dict] = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        hits.append({"text": doc, "metadata": meta, "distance": dist})
    return hits
