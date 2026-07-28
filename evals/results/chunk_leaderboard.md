# Chunk-Size Ablation (hybrid retrieval)

Run `20260724T165604Z` · top-k 5. Evidence for the chunking decision (the choice itself is an owner decision).

| Chunking | Retr hit% | Recall@k | MRR | nDCG@k | RAG acc% | Cite% | Latency |
|---|---|---|---|---|---|---|---|
| **chunk256/32** | 91.7 | 0.875 | 0.651 | 0.689 | 94.4 | 66.7 | 1.285 |
| **chunk512/64** | 91.7 | 0.833 | 0.669 | 0.713 | 92.6 | 79.2 | 1.376 |
| **chunk1024/128** ⭐ | 91.7 | 0.833 | 0.715 | 0.754 | 96.3 | 66.7 | 1.446 |

## Per-document RAG accuracy (%)

| Chunking | apple-10k | rag-paper | bitcoin |
|---|---|---|---|
| **chunk256/32** | 100.0 | 87.5 | 93.8 |
| **chunk512/64** | 100.0 | 87.5 | 87.5 |
| **chunk1024/128** | 100.0 | 93.8 | 93.8 |
