"""Smoke tests for the chunker (no API keys required)."""

from docintel.chunk import chunk_pages
from docintel.ingest import Page


def test_chunking_produces_overlapping_windows():
    text = " ".join(f"word{i}" for i in range(2000))
    pages = [Page(doc_id="doc", page_number=1, text=text)]
    chunks = chunk_pages(pages, chunk_tokens=100, overlap_tokens=20)
    assert len(chunks) > 1
    assert all(c.doc_id == "doc" for c in chunks)
    assert all(c.page_number == 1 for c in chunks)
    # ids are unique
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_overlap_must_be_smaller_than_chunk():
    pages = [Page(doc_id="d", page_number=1, text="hello world")]
    try:
        chunk_pages(pages, chunk_tokens=50, overlap_tokens=50)
    except ValueError:
        return
    raise AssertionError("expected ValueError when overlap >= chunk size")
