"""Stage 1 — ingest: PDF -> clean text with page metadata.

Foundation stage (Claude-authored). Turns a source document into a list of
page records we can chunk. Kept deliberately simple for the naive v0 pipeline;
section-aware parsing comes in later weeks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Page:
    """One page of a source document."""

    doc_id: str
    page_number: int  # 1-indexed
    text: str


def load_pdf(path: str | Path) -> list[Page]:
    """Read a PDF into per-page text records.

    Args:
        path: path to the PDF (e.g. the Apple 10-K in data/raw/).

    Returns:
        One Page per page that contains extractable text.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No document at {path}. See data/raw/README.md.")

    reader = PdfReader(str(path))
    doc_id = path.stem
    pages: list[Page] = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(Page(doc_id=doc_id, page_number=i, text=text))
    return pages
