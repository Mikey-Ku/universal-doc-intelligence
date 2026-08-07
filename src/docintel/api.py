"""FastAPI service for the document-RAG pipeline.

Endpoints:
  GET  /                -> the chat UI (static single page)
  GET  /collections     -> indexed documents and their chunk counts
  POST /index           -> index a PDF into a named collection
  POST /query           -> traced retrieve->generate, structured answer

Run:
    uv run uvicorn docintel.api:app --reload
    # then open http://127.0.0.1:8000
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .pipeline import index_document
from .service import answer_query
from .store import list_collections

app = FastAPI(title="Universal Document Intelligence", version="0.1.0")
_WEB = Path(__file__).resolve().parent / "web" / "index.html"
_STYLESHEET = Path(__file__).resolve().parent / "web" / "mk-ui.css"


class QueryRequest(BaseModel):
    question: str
    collection: str | None = None
    strategy: str = "hybrid"
    rerank: bool = False
    top_k: int = 5


class IndexRequest(BaseModel):
    path: str
    collection: str


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return _WEB.read_text(encoding="utf-8")


@app.get("/mk-ui.css")
def stylesheet() -> Response:
    """The vendored element collection the page is built from.

    Served as its own file rather than inlined into the HTML so the browser
    can cache it across queries, and so the vendored copy stays a recognisable
    duplicate of its upstream file that `diff` can check.
    """
    return Response(
        _STYLESHEET.read_text(encoding="utf-8"),
        media_type="text/css",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.get("/collections")
def collections() -> list[dict]:
    return list_collections()


@app.post("/index")
def index(req: IndexRequest) -> dict:
    if not Path(req.path).exists():
        raise HTTPException(404, f"No document at {req.path}")
    n = index_document(req.path, collection=req.collection)
    return {"collection": req.collection, "chunks_indexed": n}


@app.post("/query")
def query(req: QueryRequest) -> dict:
    if not req.question.strip():
        raise HTTPException(400, "question is required")
    try:
        return answer_query(
            req.question, collection=req.collection,
            strategy=req.strategy, rerank=req.rerank, top_k=req.top_k,
        )
    except RuntimeError as exc:
        # A missing API key surfaces here, several layers below the request, as
        # a plain RuntimeError. Left alone it becomes a 500 that reads
        # "Internal Server Error" in the browser, which describes a broken
        # server rather than an unconfigured one and sends you reading a
        # traceback to learn something the message already said.
        raise HTTPException(503, str(exc)) from exc
