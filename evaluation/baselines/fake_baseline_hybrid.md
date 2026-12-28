# RAGForge Evaluation Report

- **Run ID:** d0c4ac3c-ea40-4653-b139-0db9bf66458f
- **Status:** completed
- **Dataset:** sample (version 1.0.0)
- **Queries:** 7
- **Evaluation type:** both
- **Embedding:** fake / fake-hash-v1 (dimension 1536)
- **Chunking:** recursive (chunk_size=400, chunk_overlap=60, tokenizer=approx-word-punct-v1)
- **Retrieval:** strategy=hybrid, top_k=5, min_similarity=None, reranker=lexical, hybrid_candidate_k=20, rrf_k=60, rerank_candidate_k=20
- **Generation:** provider=fake, model=fake-grounded-v1, prompt_version=grounded-v1
- **RAGAS requested:** no
- **Total latency (ms):** 414.95

> Note: this run used the deterministic fake embedding and generation provider(s). Results are a repeatable pipeline smoke baseline, not a claim about semantic retrieval or answer quality.

## Retrieval metrics (deterministic)

Means across queries at each K. Precision@K uses K as the denominator; duplicate retrieved identifiers are deduplicated by first rank. `(defined/total)` is shown when some queries have no defined value.

| K | Recall@{k} | Precision@{k} | Hit Rate@{k} | MRR@{k} | NDCG@{k} |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 3 | 1.0000 | 0.3333 | 1.0000 | 1.0000 | 1.0000 |
| 5 | 1.0000 | 0.2000 | 1.0000 | 1.0000 | 1.0000 |

Label modes: document=7.

Per-query ranked results and metric values are in the machine-readable results.

## Generation signals (deterministic)

These signals are deterministic bookkeeping, not LLM quality judgements.

| Signal | Value |
| --- | --- |
| Samples | 7 |
| Abstained samples | 0 (rate 0.0000) |
| LLM calls | 7 |
| Samples with invalid citation markers | 0 |
| Invalid citation markers (total) | 0 |
| Average citations per answered sample | 2.0000 |
| Average total latency (ms) | 56.88 |

### RAGAS metrics (LLM-judged)

RAGAS metrics were not evaluated for this run (not_requested).

## Notes

- Deterministic metrics are computed locally from labels and are reproducible for the recorded configuration.
- LLM-judged RAGAS metrics (when present) are separated from deterministic signals. The run config records adapter/transport/package version and best-effort evaluator identity; verify evaluator requirements against the installed RAGAS version.
- Do not claim quality improvements without comparable runs using the same dataset and configuration.
