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


def test_missing_credentials_answer_with_503_not_500(monkeypatch):
    """An unconfigured server should say so, not return "Internal Server Error".

    A missing API key raises a plain RuntimeError several layers below the
    request handler. Without translation it becomes a 500, which describes a
    broken server rather than an unconfigured one, and sends whoever hit it to
    read a traceback to learn something the exception message already said.
    """
    def boom(*_a, **_k):
        raise RuntimeError("OPENAI_API_KEY not set, copy .env.example to .env.")

    monkeypatch.setattr(api, "answer_query", boom)
    r = client.post("/query", json={"question": "hi", "collection": "c"})
    assert r.status_code == 503
    assert "OPENAI_API_KEY" in r.json()["detail"]


def test_the_page_styles_itself_from_the_vendored_collection():
    """The UI is built on mk-ui, so the stylesheet has to actually be served.

    The page links /mk-ui.css. If that route regresses the page still returns
    200 and still renders, just entirely unstyled, so nothing else here would
    catch it.
    """
    assert 'href="/mk-ui.css"' in client.get("/").text
    r = client.get("/mk-ui.css")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/css")
    assert "--mk-accent" in r.text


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
