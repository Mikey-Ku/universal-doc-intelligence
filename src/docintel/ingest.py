"""Stage 1 — ingest: source document -> clean text with page metadata.

Turns a source document into page records that can be chunked and cited.
``load_document`` dispatches by file type:

  - PDF  -> one record per real page (native page numbers).
  - HTML -> text extracted and split into fixed-size synthetic "pages", so SEC
    EDGAR filings (served as ``.htm`` with no pagination) are usable end-to-end
    alongside PDFs. Synthetic page numbers are sequential blocks, not printed
    pages — citations point to a block of the extracted text.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

# Words per synthetic page for HTML (roughly one printed page of prose).
HTML_WORDS_PER_PAGE = 450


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


def load_html(path: str | Path, words_per_page: int = HTML_WORDS_PER_PAGE) -> list[Page]:
    """Read an HTML document into fixed-size synthetic page records.

    HTML filings (e.g. SEC EDGAR ``.htm``) have no pagination, so the extracted
    text is split into ``words_per_page``-word blocks and numbered sequentially.
    """
    import warnings

    from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No document at {path}.")

    # SEC EDGAR primary documents are inline XBRL (.htm); parsing them as HTML is
    # intentional and the resulting warning is noise.
    warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    words = soup.get_text(" ").split()

    doc_id = path.stem
    pages: list[Page] = []
    for i, start in enumerate(range(0, len(words), words_per_page), start=1):
        block = " ".join(words[start : start + words_per_page]).strip()
        if block:
            pages.append(Page(doc_id=doc_id, page_number=i, text=block))
    return pages


def load_document(path: str | Path, **kwargs) -> list[Page]:
    """Load a source document, dispatching on file extension (PDF or HTML)."""
    suffix = Path(path).suffix.lower()
    if suffix in {".htm", ".html"}:
        return load_html(path, **kwargs)
    return load_pdf(path)
