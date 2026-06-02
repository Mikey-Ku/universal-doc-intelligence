"""End-to-end naive RAG pipeline — Week 1 milestone.

Two entry points:
  - `index_document(path)`  : ingest -> chunk -> embed -> store
  - `answer(question)`      : retrieve -> generate

CLI:
  uv run python -m docintel.pipeline --index data/raw/apple-10k.pdf
  uv run python -m docintel.pipeline "What were Apple's total net sales in fiscal 2023?"
"""

from __future__ import annotations

import argparse

import structlog

from .chunk import chunk_pages
from .embed import embed_texts
from .generate import generate_answer
from .ingest import load_pdf
from .retrieve import retrieve
from .store import upsert

log = structlog.get_logger()


def index_document(path: str) -> int:
    """Run ingest -> chunk -> embed -> store. Returns the number of chunks indexed."""
    pages = load_pdf(path)
    log.info("ingested", path=path, pages=len(pages))
    chunks = chunk_pages(pages)
    log.info("chunked", chunks=len(chunks))
    vectors = embed_texts([c.text for c in chunks])
    log.info("embedded", vectors=len(vectors))
    upsert(chunks, vectors)
    log.info("stored", collection_size=len(chunks))
    return len(chunks)


def answer(question: str, top_k: int = 5) -> str:
    """Run retrieve -> generate and return the grounded answer."""
    chunks = retrieve(question, top_k=top_k)
    log.info("retrieved", question=question, hits=len(chunks))
    return generate_answer(question, chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Naive RAG pipeline.")
    parser.add_argument("--index", metavar="PDF", help="index a document, then exit")
    parser.add_argument("question", nargs="?", help="question to answer")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    if args.index:
        n = index_document(args.index)
        print(f"Indexed {n} chunks.")
        return

    if not args.question:
        parser.error("provide a question, or --index <pdf> to build the index first")

    print(answer(args.question, top_k=args.top_k))


if __name__ == "__main__":
    main()
