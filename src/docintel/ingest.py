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

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

# Words per synthetic page for HTML (roughly one printed page of prose).
HTML_WORDS_PER_PAGE = 450

# SEC filings do not use real heading tags — section headings are styled spans —
# so sections are detected from the text stream ("Item 1A. Risk Factors").
_SECTION_MARKER = re.compile(r"^Item$", re.I)
_ITEM_NUMBER = re.compile(r"^\d+[A-Za-z]?\.$")
# Markers closer together than this are the table of contents, not real sections.
_MIN_SECTION_GAP_WORDS = 200
_MAX_TITLE_WORDS = 10


@dataclass
class Page:
    """One page of a source document."""

    doc_id: str
    page_number: int  # 1-indexed
    text: str
    section: str = ""  # human-meaningful anchor, e.g. "Item 1A. Risk Factors"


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
    Each page also carries a ``section`` anchor — a meaningful citation unit for
    a source where "page number" is an artefact of chunking.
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
    headings = [h.get_text(" ").split() for h in soup.find_all(re.compile(r"^h[1-6]$"))]
    words = soup.get_text(" ").split()

    # Ordinary HTML has real heading tags; filings fake them with styled spans, so
    # fall back to scanning the text for "Item 1A."-style markers.
    sections = _sections_from_headings(words, headings) or detect_sections(words)
    doc_id = path.stem
    pages: list[Page] = []
    for i, start in enumerate(range(0, len(words), words_per_page), start=1):
        block = " ".join(words[start : start + words_per_page]).strip()
        if block:
            pages.append(
                Page(
                    doc_id=doc_id,
                    page_number=i,
                    text=block,
                    section=section_at(sections, start),
                )
            )
    return pages


def _sections_from_headings(
    words: list[str], headings: list[list[str]]
) -> list[tuple[int, str]]:
    """Anchor sections at real ``<h1>``-``<h6>`` headings, by position in the text."""
    sections: list[tuple[int, str]] = []
    cursor = 0
    for heading in headings:
        if not heading:
            continue
        for i in range(cursor, len(words) - len(heading) + 1):
            if words[i : i + len(heading)] == heading:
                sections.append((i, " ".join(heading)))
                cursor = i + len(heading)
                break
    return sections


def _heading_title(candidates: list[str]) -> str:
    """Take the heading words that follow an item marker.

    Filing headings are set in upper case ("RISK FACTORS Investing in ..."), so
    the title is the leading run of non-lower-case words; body text starts at the
    first word containing a lower-case letter. Bare numbers end the title too —
    in a table of contents they are page references, not part of the heading.
    """
    title: list[str] = []
    for word in candidates:
        if any(ch.islower() for ch in word) or word.isdigit():
            break
        title.append(word)
    return " ".join(title).strip(" .,")


def detect_sections(words: list[str]) -> list[tuple[int, str]]:
    """Find ``(word_index, section_title)`` anchors in a document's word stream.

    Matches "Item 1A. Risk Factors"-style headings used by SEC filings. Markers
    packed closer than ``_MIN_SECTION_GAP_WORDS`` are treated as a table of
    contents (where every item appears within a few words) and skipped, so only
    the real section bodies become anchors.
    """
    raw: list[tuple[int, str]] = []
    for i, word in enumerate(words[:-1]):
        if not _SECTION_MARKER.match(word) or not _ITEM_NUMBER.match(words[i + 1]):
            continue
        title = _heading_title(words[i + 2 : i + 2 + _MAX_TITLE_WORDS])
        raw.append((i, f"Item {words[i + 1]} {title}".strip()))

    sections: list[tuple[int, str]] = []
    for index, title in raw:
        if sections and index - sections[-1][0] < _MIN_SECTION_GAP_WORDS:
            sections[-1] = (index, title)  # still in the ToC: keep only the latest
            continue
        sections.append((index, title))
    return sections


def section_at(sections: list[tuple[int, str]], word_index: int) -> str:
    """Return the section covering ``word_index`` (the nearest anchor at or before it)."""
    current = ""
    for index, title in sections:
        if index > word_index:
            break
        current = title
    return current


def load_document(path: str | Path, **kwargs) -> list[Page]:
    """Load a source document, dispatching on file extension (PDF or HTML)."""
    suffix = Path(path).suffix.lower()
    if suffix in {".htm", ".html"}:
        return load_html(path, **kwargs)
    return load_pdf(path)
