"""Deterministic retrieval metrics for RAGForge evaluation.

Semantics (documented in WORKFLOW_STATE.md and README):

- ``K`` must be >= 1.
- Retrieved identifiers are deduplicated keeping the first (best) rank.
- An empty relevant set yields ``None`` for every metric and is excluded from
  aggregate means (the number of defined samples is reported separately).
- Precision@K uses ``K`` as the denominator (standard precision@K), even when
  fewer than ``K`` items were retrieved.
- NDCG@K uses binary relevance with IDCG@K over ``min(K, |relevant|)`` ideal
  ranks.
- Metrics are computed at a single label granularity per query: chunk IDs, or
  document IDs/filenames depending on the dataset labels.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

METRIC_NAMES: tuple[str, ...] = ("recall", "precision", "hit_rate", "mrr", "ndcg")


def _validate_k(k: int) -> None:
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be an integer >= 1")


def _dedupe(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float | None:
    _validate_k(k)
    relevant_set = set(relevant)
    if not relevant_set:
        return None
    hits = set(_dedupe(retrieved)[:k]) & relevant_set
    return len(hits) / len(relevant_set)


def precision_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float | None:
    _validate_k(k)
    relevant_set = set(relevant)
    if not relevant_set:
        return None
    hits = set(_dedupe(retrieved)[:k]) & relevant_set
    return len(hits) / k


def hit_rate_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float | None:
    _validate_k(k)
    relevant_set = set(relevant)
    if not relevant_set:
        return None
    ranked = _dedupe(retrieved)[:k]
    return 1.0 if any(item in relevant_set for item in ranked) else 0.0


def mrr_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float | None:
    _validate_k(k)
    relevant_set = set(relevant)
    if not relevant_set:
        return None
    for rank, item in enumerate(_dedupe(retrieved)[:k], start=1):
        if item in relevant_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float | None:
    _validate_k(k)
    relevant_set = set(relevant)
    if not relevant_set:
        return None
    ranked = _dedupe(retrieved)[:k]
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, item in enumerate(ranked, start=1)
        if item in relevant_set
    )
    ideal_count = min(k, len(relevant_set))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return dcg / idcg if idcg > 0 else None


def compute_retrieval_metrics(
    retrieved: Sequence[str], relevant: Iterable[str], k: int
) -> dict[str, float | None]:
    """Compute all deterministic retrieval metrics at a single ``k``."""
    relevant_set = set(relevant)
    return {
        "recall": recall_at_k(retrieved, relevant_set, k),
        "precision": precision_at_k(retrieved, relevant_set, k),
        "hit_rate": hit_rate_at_k(retrieved, relevant_set, k),
        "mrr": mrr_at_k(retrieved, relevant_set, k),
        "ndcg": ndcg_at_k(retrieved, relevant_set, k),
    }


def aggregate_metric(values: Sequence[float | None]) -> dict[str, Any]:
    """Mean over defined values, reporting how many samples were defined."""
    defined = [value for value in values if value is not None]
    total = len(values)
    mean = round(sum(defined) / len(defined), 6) if defined else None
    return {"mean": mean, "defined": len(defined), "total": total}
