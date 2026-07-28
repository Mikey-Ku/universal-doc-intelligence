"""Stage 4 — store: chunks + vectors -> Chroma collection.

Uses a persistent local Chroma client so the index survives between runs.
"""

from __future__ import annotations

import chromadb

from .chunk import Chunk
from .config import settings


def _collection(name: str | None = None):
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    return client.get_or_create_collection(
        name=name or settings.collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def collection_count(name: str | None = None) -> int:
    """Return the number of vectors stored in a collection (0 if empty/new)."""
    return _collection(name).count()


def upsert(
    chunks: list[Chunk],
    vectors: list[list[float]],
    collection: str | None = None,
) -> None:
    """Insert/update chunks and their embeddings into the collection.

    ``collection`` selects a named collection so different documents can be
    indexed in isolation (used by the multi-document eval harness).
    """
    if len(chunks) != len(vectors):
        raise ValueError("chunks and vectors must be the same length")
    col = _collection(collection)
    col.upsert(
        ids=[c.chunk_id for c in chunks],
        embeddings=vectors,
        documents=[c.text for c in chunks],
        metadatas=[
            {"doc_id": c.doc_id, "page_number": c.page_number, "section": c.section}
            for c in chunks
        ],
    )


def list_collections() -> list[dict]:
    """List available collections with their vector counts (for the API/UI)."""
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    return [{"name": c.name, "count": c.count()} for c in client.list_collections()]


def all_chunks(collection: str | None = None) -> tuple[list[str], list[dict]]:
    """Return every (document_text, metadata) pair in a collection.

    Used by the sparse/BM25 retriever, which needs the full chunk set to build
    its keyword index.
    """
    col = _collection(collection)
    data = col.get(include=["documents", "metadatas"])
    return data["documents"], data["metadatas"]


def query(
    query_vector: list[float], top_k: int = 5, collection: str | None = None
) -> list[dict]:
    """Return the top_k most similar chunks for a query embedding."""
    col = _collection(collection)
    res = col.query(query_embeddings=[query_vector], n_results=top_k)
    hits: list[dict] = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        hits.append({"text": doc, "metadata": meta, "distance": dist})
    return hits
