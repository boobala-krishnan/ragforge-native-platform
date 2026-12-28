"""Evaluation: datasets, deterministic metrics, optional RAGAS adapter, reports."""

from ragforge.evaluation.dataset import (
    EvaluationDataset,
    EvaluationSample,
    load_dataset_by_name,
    load_dataset_file,
)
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
from ragforge.evaluation.ragas_adapter import (
    RagasAdapter,
    RagasOutcome,
    RagasSample,
    ragas_available,
)
from ragforge.evaluation.report import render_report_markdown
from ragforge.evaluation.service import EvaluationPlan, EvaluationService

__all__ = [
    "METRIC_NAMES",
    "EvaluationDataset",
    "EvaluationPlan",
    "EvaluationSample",
    "EvaluationService",
    "RagasAdapter",
    "RagasOutcome",
    "RagasSample",
    "aggregate_metric",
    "compute_retrieval_metrics",
    "hit_rate_at_k",
    "load_dataset_by_name",
    "load_dataset_file",
    "mrr_at_k",
    "ndcg_at_k",
    "precision_at_k",
    "ragas_available",
    "recall_at_k",
    "render_report_markdown",
]
