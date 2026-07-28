# Ablation Leaderboard

Run `20260724T230232Z` · top-k 5 · corpus = 4 documents

| Config | Retr hit% | Recall@k | MRR | nDCG@k | RAG acc% | Cite% | Halluc% | Latency | Cost/q |
|---|---|---|---|---|---|---|---|---|---|
| **dense** | 77.4 | 0.723 | 0.653 | 0.672 | 87.1 | 64.5 | 0.000 | 1.231 | 0.000 |
| **bm25** | 64.5 | 0.508 | 0.462 | 0.501 | 87.1 | 45.2 | 0.000 | 0.915 | 0.000 |
| **hybrid** | 87.1 | 0.790 | 0.647 | 0.687 | 94.3 | 61.3 | 0.000 | 1.239 | 0.000 |
| **hybrid+rerank** | 93.5 | 0.855 | 0.776 | 0.795 | 94.3 | 83.9 | 0.000 | 2.343 | 0.000 |

## Per-document RAG accuracy (%)

| Config | apple-10k | rag-paper | bitcoin | gitlab-10k |
|---|---|---|---|---|
| **dense** | 90.9 | 62.5 | 93.8 | 100.0 |
| **bm25** | 90.9 | 87.5 | 93.8 | 75.0 |
| **hybrid** | 100.0 | 87.5 | 93.8 | 93.8 |
| **hybrid+rerank** | 100.0 | 81.2 | 93.8 | 100.0 |

## Answer accuracy — 95% CI and significance vs `dense`

Paired bootstrap over the per-question scores. At this sample size a gap is only real if it is statistically significant.

| Config | RAG acc% | 95% CI | Δ vs dense (pts) | p-value | significant |
|---|---|---|---|---|---|
| **dense** | 87.1 | [75.7, 95.7] | +0.0 | 1.0 | no |
| **bm25** | 87.1 | [77.1, 95.7] | +0.0 | 1.0 | no |
| **hybrid** | 94.3 | [88.6, 98.6] | +7.1 | 0.193 | no |
| **hybrid+rerank** | 94.3 | [87.1, 100.0] | +7.1 | 0.169 | no |
