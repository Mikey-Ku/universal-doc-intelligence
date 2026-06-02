"""Stage 6 — generate: question + retrieved chunks -> grounded answer with citations.

Foundation stage. The prompt enforces grounding (answer only from context) and
citations (cite the page numbers used) — the backbone of the faithfulness story
the eval framework will later measure.
"""

from __future__ import annotations

from anthropic import Anthropic

from .config import settings

_client: Anthropic | None = None

SYSTEM_PROMPT = (
    "You are a document-analysis assistant. Answer the user's question using ONLY "
    "the provided context passages. If the context does not contain the answer, say "
    "so plainly — do not use outside knowledge. Cite the page number(s) you relied on "
    "in the form [p.<n>] inline after each claim."
)


def _get_client() -> Anthropic:
    global _client
    if _client is None:
        if not settings.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set — copy .env.example to .env.")
        _client = Anthropic(api_key=settings.anthropic_api_key)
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
    msg = client.messages.create(
        model=settings.generation_model,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Context passages:\n\n{context}\n\nQuestion: {question}",
            }
        ],
    )
    return "".join(block.text for block in msg.content if block.type == "text")
