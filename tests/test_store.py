import pytest

from docintel.chunk import Chunk
from docintel.store import upsert


def test_upsert_requires_matching_chunks_and_vectors():
    chunks = [Chunk(chunk_id="doc-p1-0", doc_id="doc", page_number=1, text="hello")]

    with pytest.raises(ValueError, match="chunks and vectors"):
        upsert(chunks, [])
