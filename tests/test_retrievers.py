"""Tests for retrieval-strategy fusion (no network required)."""

from docintel.retrievers import HybridRetriever, _tok


class FakeRetriever:
    def __init__(self, hits):
        self._hits = hits

    def retrieve(self, question, top_k):
        return self._hits[:top_k]


def _hit(text, page):
    return {"text": text, "metadata": {"page_number": page}, "score": 1.0}


def test_tokenizer_lowercases_and_splits_on_nonalphanumeric():
    assert _tok("MIPS, top-K search!") == ["mips", "top", "k", "search"]


def test_rrf_rewards_documents_ranked_by_both_retrievers():
    shared = _hit("shared passage", 2)
    dense = FakeRetriever([_hit("dense only", 1), shared])
    sparse = FakeRetriever([shared, _hit("sparse only", 3)])
    hybrid = HybridRetriever(dense, sparse, rrf_k=60, pool=10)

    ranked = hybrid.retrieve("q", top_k=3)
    # the passage both retrievers surface should win the fusion
    assert ranked[0]["text"] == "shared passage"
    assert {r["text"] for r in ranked} == {"shared passage", "dense only", "sparse only"}


def test_hybrid_respects_top_k():
    dense = FakeRetriever([_hit(f"d{i}", i) for i in range(5)])
    sparse = FakeRetriever([_hit(f"s{i}", i + 10) for i in range(5)])
    ranked = HybridRetriever(dense, sparse).retrieve("q", top_k=3)
    assert len(ranked) == 3


def test_bm25_from_chunks_needs_no_vector_store():
    from docintel.retrievers import BM25Retriever

    r = BM25Retriever.from_chunks(
        ["the block reward halves", "apple net sales were up", "proof of work chain"],
        [{"page_number": 3}, {"page_number": 12}, {"page_number": 5}],
    )
    hits = r.retrieve("what were net sales", 2)
    assert hits[0]["metadata"]["page_number"] == 12
    assert len(hits) == 2
