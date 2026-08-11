import pytest

from docintel import store
from docintel.chunk import Chunk
from docintel.store import describe, list_collections, upsert


def test_upsert_requires_matching_chunks_and_vectors():
    chunks = [Chunk(chunk_id="doc-p1-0", doc_id="doc", page_number=1, text="hello")]

    with pytest.raises(ValueError, match="chunks and vectors"):
        upsert(chunks, [])


@pytest.fixture
def scratch_store(tmp_path, monkeypatch):
    """Point the store at a throwaway Chroma directory."""
    monkeypatch.setattr(store.settings, "chroma_dir", tmp_path / "chroma")
    return tmp_path


def test_describe_is_reported_by_list_collections(scratch_store):
    describe("demo", title="Apple Inc. FY2023 Form 10-K", experiment=False)

    entry = next(c for c in list_collections() if c["name"] == "demo")
    assert entry["title"] == "Apple Inc. FY2023 Form 10-K"
    assert entry["experiment"] is False


def test_describe_survives_being_called_twice(scratch_store):
    """Chroma keeps its own config in the same metadata mapping it hands back.

    Merging that mapping straight back into a modify is rejected as an attempt
    to change the collection's distance function, so a second describe on an
    existing collection used to raise. It has to be idempotent, because the
    eval harness calls it on every run to backfill older indexes.
    """
    describe("demo", title="first", experiment=False)
    describe("demo", title="second", experiment=True)

    entry = next(c for c in list_collections() if c["name"] == "demo")
    assert entry["title"] == "second"
    assert entry["experiment"] is True


def test_untitled_collections_report_empty_title(scratch_store):
    """The UI falls back to the collection name, so absence must not be None."""
    store._collection("bare")

    entry = next(c for c in list_collections() if c["name"] == "bare")
    assert entry["title"] == ""
    assert entry["experiment"] is False
