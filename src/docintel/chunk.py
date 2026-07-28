"""Stage 2 — chunk: page text -> retrievable chunks.

The current implementation uses a fixed token window with overlap. This keeps the
baseline pipeline simple and gives the evaluation harness a clear starting point.
Tune chunk size, overlap, and metadata once retrieval results are measured.
"""

from __future__ import annotations

from dataclasses import dataclass

import tiktoken

from .ingest import Page

# Baseline defaults. Tune with retrieval and answer-quality measurements.
DEFAULT_CHUNK_TOKENS = 512
DEFAULT_OVERLAP_TOKENS = 64
_ENCODER = tiktoken.get_encoding("cl100k_base")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    page_number: int
    text: str
    section: str = ""  # section anchor inherited from the source page


def chunk_pages(
    pages: list[Page],
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> list[Chunk]:
    """Token-window chunker with overlap.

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
                    section=page.section,
                )
            )
    return chunks
