"""Stage 2 — chunk: page text -> retrievable chunks.

⚠️  THIS IS A PROJECT-DECISION STAGE — it's Michael's to own (hard rule #2).
Chunking strategy is one of the highest-leverage decisions in a RAG system and a
classic interview topic. The naive token-window chunker below is a *placeholder v0*
so the pipeline runs end-to-end. Before week 2 closes, Michael should:

  TODO(michael): decide and DEFEND the chunking strategy. Questions to answer in
    your own words (this becomes a learning-log entry + Notion concept):
      - Fixed-size vs. recursive/structural vs. semantic chunking? Why for a 10-K?
      - Chunk size and overlap — what tradeoff are you making (recall vs. precision vs. cost)?
      - What metadata travels with each chunk, and why does retrieval need it?
    Then replace / tune `chunk_pages` and write up the reasoning.
"""

from __future__ import annotations

from dataclasses import dataclass

import tiktoken

from .ingest import Page

# v0 placeholder defaults — tune these as part of the chunking decision.
DEFAULT_CHUNK_TOKENS = 512
DEFAULT_OVERLAP_TOKENS = 64
_ENCODER = tiktoken.get_encoding("cl100k_base")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    page_number: int
    text: str


def chunk_pages(
    pages: list[Page],
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> list[Chunk]:
    """Naive token-window chunker (v0 placeholder — see module docstring).

    Splits each page independently into overlapping token windows.
    """
    chunks: list[Chunk] = []
    step = chunk_tokens - overlap_tokens
    if step <= 0:
        raise ValueError("overlap_tokens must be smaller than chunk_tokens")

    for page in pages:
        tokens = _ENCODER.encode(page.text)
        for start in range(0, len(tokens), step):
            window = tokens[start : start + chunk_tokens]
            if not window:
                continue
            text = _ENCODER.decode(window)
            chunk_id = f"{page.doc_id}-p{page.page_number}-{start}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=page.doc_id,
                    page_number=page.page_number,
                    text=text,
                )
            )
    return chunks
