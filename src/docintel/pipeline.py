"""End-to-end RAG pipeline.

Two entry points:
  - `index_document(path)`  : ingest -> chunk -> embed -> store
  - `answer(question)`      : retrieve -> generate

Retrieval defaults to ``hybrid`` (dense + BM25 fused with reciprocal rank
fusion), the same default as the API and the evaluation harness, so the CLI
answers with the configuration the published numbers were measured on.

CLI:
  uv run python -m docintel.pipeline --index data/raw/apple-10k.pdf
  uv run python -m docintel.pipeline "What were Apple's total net sales in fiscal 2023?"
  uv run python -m docintel.pipeline --strategy dense "..."   # dense | bm25 | hybrid
"""

from __future__ import annotations

import argparse
from pathlib import Path

import structlog

from .chunk import DEFAULT_CHUNK_TOKENS, DEFAULT_OVERLAP_TOKENS, chunk_pages
from .embed import embed_texts
from .generate import generate_answer
from .ingest import load_document
from .retrievers import build_retriever
from .store import describe, upsert

log = structlog.get_logger()


def index_document(
    path: str,
    collection: str | None = None,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    title: str | None = None,
    experiment: bool = False,
) -> int:
    """Run ingest -> chunk -> embed -> store. Returns the number of chunks indexed.

    ``collection`` targets a named vector collection so multiple documents can be
    indexed and evaluated in isolation. ``chunk_tokens`` / ``overlap_tokens`` let
    the chunk-size ablation index the same document under different chunkings.
    Accepts PDF or HTML sources (see ``ingest.load_document``).

    ``title`` is the human name for the document, recorded on the collection so
    the UI can offer "Apple Inc. FY2023 Form 10-K" rather than a collection name.
    ``experiment`` marks an index built to be measured rather than queried.
    """
    pages = load_document(path)
    log.info("ingested", path=path, pages=len(pages))
    chunks = chunk_pages(pages, chunk_tokens=chunk_tokens, overlap_tokens=overlap_tokens)
    log.info("chunked", chunks=len(chunks))
    vectors = embed_texts([c.text for c in chunks])
    log.info("embedded", vectors=len(vectors))
    upsert(chunks, vectors, collection=collection)
    describe(collection, title=title or Path(path).stem, experiment=experiment)
    log.info("stored", collection_size=len(chunks))
    return len(chunks)


def answer(
    question: str,
    top_k: int = 5,
    collection: str | None = None,
    strategy: str = "hybrid",
) -> str:
    """Run retrieve -> generate and return the grounded answer."""
    retriever = build_retriever(collection, strategy=strategy)
    chunks = retriever.retrieve(question, top_k)
    log.info("retrieved", question=question, strategy=strategy, hits=len(chunks))
    return generate_answer(question, chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Document RAG pipeline.")
    parser.add_argument("--index", metavar="PDF", help="index a document, then exit")
    parser.add_argument("question", nargs="?", help="question to answer")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--strategy", choices=["dense", "bm25", "hybrid"], default="hybrid",
        help="retrieval strategy (default: hybrid, as in the API and the eval)",
    )
    args = parser.parse_args()

    if args.index:
        n = index_document(args.index)
        print(f"Indexed {n} chunks.")
        return

    if not args.question:
        parser.error("provide a question, or --index <pdf> to build the index first")

    print(answer(args.question, top_k=args.top_k, strategy=args.strategy))


if __name__ == "__main__":
    main()
