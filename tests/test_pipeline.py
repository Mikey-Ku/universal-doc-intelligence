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

    monkeypatch.setattr("docintel.pipeline.load_document", fake_load_document)
    monkeypatch.setattr("docintel.pipeline.chunk_pages", fake_chunk_pages)
    monkeypatch.setattr("docintel.pipeline.embed_texts", fake_embed_texts)
    monkeypatch.setattr("docintel.pipeline.upsert", fake_upsert)

    assert index_document("data/raw/demo.pdf") == 1
    assert calls == [
        ("load_document", "data/raw/demo.pdf"),
        ("chunk_pages", pages),
        ("embed_texts", ["Revenue was $10."]),
        ("upsert", (chunks, vectors)),
    ]


def test_answer_retrieves_then_generates(monkeypatch):
    hits = [{"text": "Revenue was $10.", "metadata": {"page_number": 1}, "distance": 0.01}]
    calls: list[tuple[str, object]] = []

    def fake_retrieve(question, top_k, collection=None):
        calls.append(("retrieve", (question, top_k)))
        return hits

    def fake_generate_answer(question, chunks):
        calls.append(("generate_answer", (question, chunks)))
        return "Revenue was $10 [p.1]."

    monkeypatch.setattr("docintel.pipeline.retrieve", fake_retrieve)
    monkeypatch.setattr("docintel.pipeline.generate_answer", fake_generate_answer)

    assert answer("What was revenue?", top_k=3) == "Revenue was $10 [p.1]."
    assert calls == [
        ("retrieve", ("What was revenue?", 3)),
        ("generate_answer", ("What was revenue?", hits)),
    ]
