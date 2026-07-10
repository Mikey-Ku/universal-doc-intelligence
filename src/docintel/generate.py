"""Stage 6 — generate: question + retrieved chunks -> grounded answer with citations.

The prompt enforces grounding (answer only from context) and citations (cite the page
numbers used), which makes answer quality measurable in an evaluation harness.
"""

from __future__ import annotations

from openai import OpenAI

from .config import settings

_client: OpenAI | None = None

SYSTEM_PROMPT = (
    "You are a document-analysis assistant. Answer the user's question using ONLY "
    "the provided context passages. If the context does not contain the answer, say "
    "so plainly — do not use outside knowledge. Cite the page number(s) you relied on "
    "in the form [p.<n>] inline after each claim."
)


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY not set — copy .env.example to .env.")
        _client = OpenAI(api_key=settings.openai_api_key)
    return _client


def _format_context(chunks: list[dict]) -> str:
    blocks = []
    for c in chunks:
        page = c["metadata"].get("page_number", "?")
        blocks.append(f"[p.{page}]\n{c['text']}")
    return "\n\n---\n\n".join(blocks)


def generate_answer(question: str, chunks: list[dict]) -> str:
    """Produce a grounded, cited answer from the retrieved context."""
    client = _get_client()
    context = _format_context(chunks)
    msg = client.chat.completions.create(
        model=settings.generation_model,
        max_tokens=1024,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context passages:\n\n{context}\n\nQuestion: {question}",
            }
        ],
    )
    return msg.choices[0].message.content or ""
