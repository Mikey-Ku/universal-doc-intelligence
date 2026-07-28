"""API endpoint tests with FastAPI's TestClient (service mocked, no network)."""

from fastapi.testclient import TestClient

from docintel import api

client = TestClient(api.app)


def test_home_serves_the_chat_ui():
    r = client.get("/")
    assert r.status_code == 200
    assert "Universal Document Intelligence" in r.text


def test_collections_endpoint(monkeypatch):
    monkeypatch.setattr(api, "list_collections", lambda: [{"name": "demo", "count": 3}])
    r = client.get("/collections")
    assert r.status_code == 200
    assert r.json() == [{"name": "demo", "count": 3}]


def test_query_rejects_empty_question():
    r = client.post("/query", json={"question": "   "})
    assert r.status_code == 400


def test_query_happy_path(monkeypatch):
    monkeypatch.setattr(
        api, "answer_query",
        lambda q, **k: {"answer": "ok [p.1]", "citations": [1], "chunks": [],
                        "latency_ms": 5.0, "cost_usd": 0.0001, "usage": {}, "trace": []},
    )
    r = client.post("/query", json={"question": "hi", "collection": "c"})
    assert r.status_code == 200
    assert r.json()["citations"] == [1]


def test_index_missing_file_returns_404():
    r = client.post("/index", json={"path": "/no/such/file.pdf", "collection": "c"})
    assert r.status_code == 404


def test_index_happy_path(monkeypatch, tmp_path):
    doc = tmp_path / "d.pdf"
    doc.write_text("x")
    monkeypatch.setattr(api, "index_document", lambda path, collection: 7)
    r = client.post("/index", json={"path": str(doc), "collection": "c"})
    assert r.status_code == 200
    assert r.json() == {"collection": "c", "chunks_indexed": 7}
