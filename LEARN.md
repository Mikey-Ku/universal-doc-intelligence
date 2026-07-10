# Architecture Guide

This guide explains what the system does and how the pipeline fits together.

---

## Problem

You have a long document, such as a 100-page annual report. You want to ask
plain questions ("What were total net sales in fiscal 2023?") and get a correct,
*sourced* answer. Two simple approaches both fail:

- **Ask an LLM directly:** it has not read the source document, so it can guess or hallucinate.
- **Paste the whole document into the prompt:** too big, expensive, and the model loses
  the needle in the haystack.

## RAG

Split the job in two:

1. **Retrieve** — find the *handful of passages* in your document that are actually
   relevant to the question.
2. **Generate** — give *only those passages* + the question to the LLM and say
   "answer using just this, and cite it."

The LLM stops being a know-it-all and becomes a careful reader of *your* document.
That's the entire concept. Everything in `src/docintel/` is plumbing for these two moves.

## Embeddings

How do we "find relevant passages"? Not keyword matching — *meaning* matching.

An **embedding** turns a piece of text into a long list of numbers (a vector) that
captures its meaning. Texts with similar meaning get similar vectors. So to find
passages relevant to a question, we embed the question too, then look for the passage
vectors that are "closest" to it. That closeness search is what a **vector store** does.

## Pipeline

Open `src/docintel/` and follow the flow. Two phases:

**Phase A — build the index (run once per document):**
1. `ingest.py` → `load_pdf()` opens the PDF, extracts text page by page → list of `Page`.
2. `chunk.py` → `chunk_pages()` cuts each page into smaller overlapping pieces (`Chunk`).
   *Why cut it up?* A whole page is too coarse to retrieve precisely; tiny pieces lose
   context. The default implementation is a fixed token window with overlap.
3. `embed.py` → `embed_texts()` sends each chunk to OpenAI and gets back its vector.
4. `store.py` → `upsert()` saves the chunks + vectors in a Chroma database on disk.

**Phase B — answer a question (run every query):**
5. `retrieve.py` → `retrieve()` embeds your question and asks the store for the top-k
   closest chunks.
6. `generate.py` → `generate_answer()` builds a prompt: the retrieved chunks as context +
   your question, with a system prompt that forces "answer only from context, cite pages."
   Sends it to OpenAI, returns the grounded answer.

`pipeline.py` is the conductor: `--index <pdf>` runs Phase A; a question runs Phase B.

## Evaluation Direction

The product goal is not just to answer questions, but to measure whether the answers are
useful and grounded. The evaluation harness should compare:

- whether the retriever finds the right source pages
- whether the answer uses only retrieved context
- whether citations match the supporting passages
- latency and API cost per query
- performance against a vanilla LLM baseline

## Review Questions

- [ ] Why does plain prompting hallucinate, and how does retrieval reduce that?
- [ ] What *is* an embedding, and why does vector similarity ≈ meaning similarity?
- [ ] Why chunk at all? What breaks if chunks are too big? too small?
- [ ] What does the vector store actually do at query time?
- [ ] How does the generation prompt enforce grounding and citations?
- [ ] What would you *measure* to claim this system is better than just asking an LLM?
