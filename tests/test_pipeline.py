from docintel.chunk import Chunk
from docintel.ingest import Page
from docintel.pipeline import answer, index_document


def test_index_document_runs_pipeline_stages(monkeypatch):
    pages = [Page(doc_id="demo", page_number=1, text="Revenue was $10.")]
    chunks = [Chunk(chunk_id="demo-p1-0", doc_id="demo", page_number=1, text=pages[0].text)]
    vectors = [[0.1, 0.2, 0.3]]
    calls: list[tuple[str, object]] = []

    def fake_load_document(path):
        calls.append(("load_document", path))
        return pages

    def fake_chunk_pages(loaded_pages, chunk_tokens=None, overlap_tokens=None):
        calls.append(("chunk_pages", loaded_pages))
        return chunks

    def fake_embed_texts(texts):
        calls.append(("embed_texts", texts))
        return vectors

    def fake_upsert(indexed_chunks, indexed_vectors, collection=None):
        calls.append(("upsert", (indexed_chunks, indexed_vectors)))

    # describe() must be stubbed alongside upsert. It is the second call that
    # reaches the store, and an unstubbed one writes to the developer's real
    # Chroma directory: collection=None resolves to the default collection, so
    # this test retitled it "demo" after the document's filename.
    def fake_describe(collection=None, title=None, experiment=None):
        calls.append(("describe", (collection, title, experiment)))

    monkeypatch.setattr("docintel.pipeline.load_document", fake_load_document)
    monkeypatch.setattr("docintel.pipeline.chunk_pages", fake_chunk_pages)
    monkeypatch.setattr("docintel.pipeline.embed_texts", fake_embed_texts)
    monkeypatch.setattr("docintel.pipeline.upsert", fake_upsert)
    monkeypatch.setattr("docintel.pipeline.describe", fake_describe)

    assert index_document("data/raw/demo.pdf") == 1
    assert calls == [
        ("load_document", "data/raw/demo.pdf"),
        ("chunk_pages", pages),
        ("embed_texts", ["Revenue was $10."]),
        ("upsert", (chunks, vectors)),
        # Falls back to the filename when no title is given, so a collection is
        # never left anonymous in the picker.
        ("describe", (None, "demo", False)),
    ]


def test_index_document_records_a_given_title(monkeypatch):
    """An explicit title is what the eval corpus passes for each document."""
    pages = [Page(doc_id="demo", page_number=1, text="Revenue was $10.")]
    chunks = [Chunk(chunk_id="demo-p1-0", doc_id="demo", page_number=1, text=pages[0].text)]
    described: list[tuple] = []

    monkeypatch.setattr("docintel.pipeline.load_document", lambda p: pages)
    monkeypatch.setattr("docintel.pipeline.chunk_pages", lambda p, **k: chunks)
    monkeypatch.setattr("docintel.pipeline.embed_texts", lambda t: [[0.1]])
    monkeypatch.setattr("docintel.pipeline.upsert", lambda *a, **k: None)
    monkeypatch.setattr(
        "docintel.pipeline.describe",
        lambda collection=None, title=None, experiment=None: described.append(
            (collection, title, experiment)
        ),
    )

    index_document("data/raw/demo.pdf", collection="c", title="Apple FY2023", experiment=True)
    assert described == [("c", "Apple FY2023", True)]


def test_answer_retrieves_then_generates(monkeypatch):
    hits = [{"text": "Revenue was $10.", "metadata": {"page_number": 1}, "distance": 0.01}]
    calls: list[tuple[str, object]] = []

    class FakeRetriever:
        def retrieve(self, question, top_k):
            calls.append(("retrieve", (question, top_k)))
            return hits

    def fake_build_retriever(collection=None, strategy="dense", **kw):
        calls.append(("build_retriever", (collection, strategy)))
        return FakeRetriever()

    def fake_generate_answer(question, chunks):
        calls.append(("generate_answer", (question, chunks)))
        return "Revenue was $10 [p.1]."

    monkeypatch.setattr("docintel.pipeline.build_retriever", fake_build_retriever)
    monkeypatch.setattr("docintel.pipeline.generate_answer", fake_generate_answer)

    assert answer("What was revenue?", top_k=3) == "Revenue was $10 [p.1]."
    assert calls == [
        # The CLI uses the same default retriever as the API and the eval.
        ("build_retriever", (None, "hybrid")),
        ("retrieve", ("What was revenue?", 3)),
        ("generate_answer", ("What was revenue?", hits)),
    ]


def test_answer_strategy_can_be_overridden(monkeypatch):
    seen: list[str] = []

    class FakeRetriever:
        def retrieve(self, question, top_k):
            return []

    def fake_build_retriever(collection=None, strategy="dense", **kw):
        seen.append(strategy)
        return FakeRetriever()

    monkeypatch.setattr("docintel.pipeline.build_retriever", fake_build_retriever)
    monkeypatch.setattr("docintel.pipeline.generate_answer", lambda q, c: "n/a")
    answer("q", strategy="dense")
    assert seen == ["dense"]
