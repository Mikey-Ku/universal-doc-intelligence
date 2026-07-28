"""Service-layer tests with the model/retriever mocked (no network)."""

from docintel import service


class FakeRetriever:
    def retrieve(self, question, top_k):
        return [
            {"text": "Net sales were $383B.", "metadata": {"page_number": 31}, "score": 0.9},
            {"text": "Other context.", "metadata": {"page_number": 5}, "score": 0.4},
        ]


def _patch(monkeypatch):
    monkeypatch.setattr(service, "build_retriever", lambda *a, **k: FakeRetriever())
    monkeypatch.setattr(
        service, "generate_answer_with_usage",
        lambda q, chunks: ("Net sales were $383B [p.31].",
                           {"prompt_tokens": 100, "completion_tokens": 10}),
    )


def test_answer_query_returns_structured_result(monkeypatch):
    _patch(monkeypatch)
    out = service.answer_query("q", collection="c", strategy="hybrid", top_k=2)
    assert out["answer"].endswith("[p.31].")
    assert out["citations"] == [31]
    assert len(out["chunks"]) == 2
    assert out["chunks"][0]["page"] == 31
    assert out["cost_usd"] > 0
    assert out["usage"]["prompt_tokens"] == 100


def test_answer_query_trace_has_retrieve_and_generate_spans(monkeypatch):
    _patch(monkeypatch)
    out = service.answer_query("q", collection="c")
    top = out["trace"][0]
    assert top["name"] == "rag.query"
    child_names = [c["name"] for c in top["children"]]
    assert child_names == ["retrieve", "generate"]
    retrieve_span = top["children"][0]
    assert retrieve_span["attributes"]["hits"] == 2
    assert retrieve_span["attributes"]["pages"] == [31, 5]
