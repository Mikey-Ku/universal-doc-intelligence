"""Stage 6 — generate: question + retrieved chunks -> grounded answer with citations.

The prompt enforces grounding (answer only from context) and citations (cite the page
numbers used), which makes answer quality measurable in an evaluation harness.
"""

from __future__ import annotations

import re

from openai import OpenAI

from .config import settings

_client: OpenAI | None = None
_client_provider: str | None = None

SYSTEM_PROMPT = (
    "You are a document-analysis assistant. Answer the user's question using ONLY "
    "the provided context passages. If the context does not contain the answer, say "
    "so plainly — do not use outside knowledge. Cite the page number(s) you relied on "
    "in the form [p.<n>] inline after each claim."
)


def _get_client() -> OpenAI:
    """Return the chat client for the configured generation provider.

    Ollama serves the OpenAI chat-completions API, so a local open-weight model
    is a base-URL change rather than a second code path. Keeping one code path
    is the point: a comparison between two generators only means something if
    the prompt, the temperature, and the response parsing are identical on both
    sides, and the easiest way to guarantee that is for there to be one of each.

    The cached client is keyed on the provider so switching providers inside a
    single process rebuilds it instead of silently reusing the previous one.
    """
    global _client, _client_provider
    if _client is None or _client_provider != settings.generation_provider:
        if settings.generation_provider == "ollama":
            # Local server, no credential involved. The SDK still requires the
            # argument, so it gets a placeholder rather than a real secret.
            _client = OpenAI(base_url=settings.ollama_base_url, api_key="ollama")
        else:
            if not settings.openai_api_key:
                raise RuntimeError("OPENAI_API_KEY not set — copy .env.example to .env.")
            _client = OpenAI(api_key=settings.openai_api_key)
        _client_provider = settings.generation_provider
    return _client


def _format_context(chunks: list[dict]) -> str:
    """Render retrieved chunks as labelled context blocks.

    The section anchor is shown alongside the page so the model knows where a
    passage sits in the document. The citation contract stays ``[p.<n>]`` so
    citation accuracy remains comparable across runs.
    """
    blocks = []
    for c in chunks:
        page = c["metadata"].get("page_number", "?")
        section = c["metadata"].get("section") or ""
        header = f"[p.{page}]" + (f" — {section}" if section else "")
        blocks.append(f"{header}\n{c['text']}")
    return "\n\n---\n\n".join(blocks)


def generate_answer_with_usage(
    question: str, chunks: list[dict]
) -> tuple[str, dict[str, int]]:
    """Produce a grounded, cited answer and return it with token-usage counts.

    Returns:
        (answer_text, usage) where usage has ``prompt_tokens`` and
        ``completion_tokens``. The evaluation harness uses the usage to compute
        the per-query API cost.
    """
    client = _get_client()
    context = _format_context(chunks)
    msg = client.chat.completions.create(
        model=settings.generation_model,
        max_tokens=1024,
        temperature=0,  # deterministic grounded answers -> reproducible evals
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context passages:\n\n{context}\n\nQuestion: {question}",
            },
        ],
    )
    usage = {
        "prompt_tokens": getattr(msg.usage, "prompt_tokens", 0),
        "completion_tokens": getattr(msg.usage, "completion_tokens", 0),
    }
    return msg.choices[0].message.content or "", usage


def generate_answer(question: str, chunks: list[dict]) -> str:
    """Produce a grounded, cited answer from the retrieved context."""
    answer, _usage = generate_answer_with_usage(question, chunks)
    return answer


# The prompt asks for ``[p.<n>]``, but models do not all follow it to the letter.
# Granite 3.3 8B copied the placeholder brackets (``[p.<1>, p.<38>]``) and listed
# several pages in one group (``[p.23, p.38]``, ``[p.<16> and p.<17>]``). A parser
# that only accepted ``[p.12]`` read those answers as uncited, which hid five of
# the six times Granite cited a page it had never been shown.
_CITATION_GROUP = re.compile(r"[\[(]([^\[\]()]*)[\])]")
_FIRST_PAGE = re.compile(r"\b(?:pp?|pages?)\.?\s*<?\s*(\d+)\s*>?", re.I)
_NEXT_PAGE = re.compile(r"\s*(,|and|&|to|-|–)\s*<?\s*(\d+)\s*>?", re.I)
_MAX_RANGE = 10  # "pp. 12-14" expands; a wider span is more likely a typo than a citation


def parse_citations(answer: str) -> list[int]:
    """Page numbers the answer cites, in order, repeats kept.

    Reads bracketed or parenthesised groups that start with a page marker
    (``p.``, ``pp.``, ``page``), then any pages listed after it in the same group.
    A number is only taken when a page marker or a list separator comes right
    before it, so ``[p.94, Item 7]`` cites page 94 and not page 7, and a bare
    ``[1]`` is not treated as a page at all.
    """
    pages: list[int] = []
    for group in _CITATION_GROUP.findall(answer):
        pos = 0
        while first := _FIRST_PAGE.search(group, pos):
            pages.append(int(first.group(1)))
            pos = first.end()
            while more := _NEXT_PAGE.match(group, pos):
                sep, page = more.group(1).lower(), int(more.group(2))
                start = pages[-1]
                if sep in {"-", "–", "to"} and 0 < page - start <= _MAX_RANGE:
                    pages.extend(range(start + 1, page + 1))
                else:
                    pages.append(page)
                pos = more.end()
    return pages


BASELINE_SYSTEM = (
    "You are a helpful assistant. Answer the user's question as accurately as you "
    "can from your own knowledge. If you are not sure, say so."
)


def generate_baseline_with_usage(question: str) -> tuple[str, dict[str, int]]:
    """Answer a question with NO retrieved context (vanilla-LLM baseline).

    Used by the eval harness to measure how much retrieval actually adds over the
    same model answering from parametric memory alone.
    """
    client = _get_client()
    msg = client.chat.completions.create(
        model=settings.generation_model,
        max_tokens=1024,
        temperature=0,
        messages=[
            {"role": "system", "content": BASELINE_SYSTEM},
            {"role": "user", "content": question},
        ],
    )
    usage = {
        "prompt_tokens": getattr(msg.usage, "prompt_tokens", 0),
        "completion_tokens": getattr(msg.usage, "completion_tokens", 0),
    }
    return msg.choices[0].message.content or "", usage
