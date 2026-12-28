from __future__ import annotations

import math

import pytest

from ragforge.evaluation.metrics import (
    METRIC_NAMES,
    aggregate_metric,
    compute_retrieval_metrics,
    hit_rate_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_perfect_ranking_at_k() -> None:
    metrics = compute_retrieval_metrics(["a", "b", "c"], ["a", "b"], 2)
    assert metrics == {
        "recall": 1.0,
        "precision": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "ndcg": 1.0,
    }
    assert set(metrics) == set(METRIC_NAMES)


def test_ranked_metrics_with_first_relevant_at_second_position() -> None:
    retrieved = ["x", "a", "b"]
    relevant = ["a", "b"]
    k1 = compute_retrieval_metrics(retrieved, relevant, 1)
    assert k1 == {"recall": 0.0, "precision": 0.0, "hit_rate": 0.0, "mrr": 0.0, "ndcg": 0.0}

    k2 = compute_retrieval_metrics(retrieved, relevant, 2)
    assert k2["recall"] == pytest.approx(0.5)
    assert k2["precision"] == pytest.approx(0.5)
    assert k2["hit_rate"] == 1.0
    assert k2["mrr"] == pytest.approx(0.5)
    expected_ndcg = (1.0 / math.log2(3)) / (1.0 + 1.0 / math.log2(3))
    assert k2["ndcg"] == pytest.approx(expected_ndcg)


def test_precision_uses_k_denominator_even_when_fewer_items_retrieved() -> None:
    assert recall_at_k(["a"], ["a"], 5) == 1.0
    assert precision_at_k(["a"], ["a"], 5) == pytest.approx(0.2)
    assert hit_rate_at_k(["a"], ["a"], 5) == 1.0
    assert mrr_at_k(["a"], ["a"], 5) == 1.0
    assert ndcg_at_k(["a"], ["a"], 5) == 1.0


def test_duplicate_retrieved_items_are_deduped_by_first_rank() -> None:
    retrieved = ["x", "a", "a", "b"]
    relevant = ["a", "b"]
    metrics = compute_retrieval_metrics(retrieved, relevant, 3)
    assert metrics["recall"] == 1.0
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["hit_rate"] == 1.0
    assert metrics["mrr"] == pytest.approx(0.5)
    expected_ndcg = (1.0 / math.log2(3) + 1.0 / math.log2(4)) / (1.0 + 1.0 / math.log2(3))
    assert metrics["ndcg"] == pytest.approx(expected_ndcg)


def test_empty_relevant_set_yields_none_for_every_metric() -> None:
    for metric in (recall_at_k, precision_at_k, hit_rate_at_k, mrr_at_k, ndcg_at_k):
        assert metric(["a", "b"], [], 3) is None
    assert all(value is None for value in compute_retrieval_metrics(["a"], [], 3).values())


def test_relevant_but_not_retrieved_is_zero_not_none() -> None:
    metrics = compute_retrieval_metrics(["x", "y"], ["a"], 2)
    assert metrics == {"recall": 0.0, "precision": 0.0, "hit_rate": 0.0, "mrr": 0.0, "ndcg": 0.0}
    empty_retrieved = compute_retrieval_metrics([], ["a"], 3)
    assert empty_retrieved == {
        "recall": 0.0,
        "precision": 0.0,
        "hit_rate": 0.0,
        "mrr": 0.0,
        "ndcg": 0.0,
    }


def test_ndcg_ideal_dcg_uses_min_k_and_relevant_count() -> None:
    # One relevant item at rank 2 with k=2: DCG = 1/log2(3), IDCG = 1 + 1/log2(3).
    assert ndcg_at_k(["x", "a"], ["a", "b", "c"], 2) == pytest.approx(
        (1.0 / math.log2(3)) / (1.0 + 1.0 / math.log2(3))
    )
    # Two relevant items at ranks 1 and 2 with k=3, one relevant item unretrieved.
    assert ndcg_at_k(["a", "b"], ["a", "b", "c"], 3) == pytest.approx(
        (1.0 + 1.0 / math.log2(3)) / (1.0 + 1.0 / math.log2(3) + 0.5)
    )
    # Perfect top-K when all relevant items fit in K and are retrieved in order.
    assert ndcg_at_k(["a", "b"], ["a", "b"], 3) == pytest.approx(1.0)
    assert ndcg_at_k(["a", "b", "x"], ["a", "b"], 3) == pytest.approx(1.0)


def test_invalid_k_is_rejected() -> None:
    for bad_k in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            recall_at_k(["a"], ["a"], bad_k)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compute_retrieval_metrics(["a"], ["a"], 0)


def test_aggregate_metric_excludes_undefined_values_and_reports_counts() -> None:
    assert aggregate_metric([1.0, None, 0.5]) == {"mean": 0.75, "defined": 2, "total": 3}
    assert aggregate_metric([None, None]) == {"mean": None, "defined": 0, "total": 2}
    assert aggregate_metric([]) == {"mean": None, "defined": 0, "total": 0}
    assert aggregate_metric([1 / 3, 1 / 3, 1 / 3])["mean"] == pytest.approx(1 / 3, abs=1e-6)
