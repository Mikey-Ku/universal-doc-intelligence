"""Stage 3 — embed: chunk text -> dense vectors (OpenAI text-embedding-3-large).

Foundation stage. Batches requests to stay under token/size limits.
"""

from __future__ import annotations

from openai import OpenAI

from .config import settings

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY not set — copy .env.example to .env.")
        _client = OpenAI(api_key=settings.openai_api_key)
    return _client


def embed_texts(texts: list[str], batch_size: int = 128) -> list[list[float]]:
    """Embed a list of texts, returning one vector per input (order preserved)."""
    client = _get_client()
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = client.embeddings.create(model=settings.embedding_model, input=batch)
        vectors.extend(item.embedding for item in resp.data)
    return vectors
