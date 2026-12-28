"""Evaluation service: dataset planning, retrieval/generation scoring, persistence."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ragforge.core.config import Settings
from ragforge.core.errors import AppValidationError, NotFoundError, RAGForgeError
from ragforge.db.records import EvaluationRunRecord
from ragforge.db.repository import Repository, RetrievalFilters
from ragforge.embeddings.base import EmbeddingProvider
from ragforge.evaluation.dataset import (
    EvaluationDataset,
    EvaluationSample,
    load_dataset_by_name,
)
from ragforge.evaluation.metrics import (
    METRIC_NAMES,
    aggregate_metric,
    compute_retrieval_metrics,
)
from ragforge.evaluation.ragas_adapter import RagasAdapter, RagasSample
from ragforge.evaluation.report import render_report_markdown
from ragforge.generation.base import LLMProvider
from ragforge.generation.prompts import PROMPT_VERSION
from ragforge.generation.service import ChatOutcome, ChatService
from ragforge.ingestion.chunking import TOKENIZER_NAME
from ragforge.retrieval.service import (
    UNSET,
    RetrievalOutcome,
    RetrievalService,
    _Unset,
    score_type_for,
)

logger = logging.getLogger(__name__)

DEFAULT_K_VALUES: tuple[int, ...] = (1, 3, 5)
EVALUATION_TYPES: tuple[str, ...] = ("retrieval", "generation", "both")
MAX_K_VALUES = 10


@dataclass(frozen=True, slots=True)
class EvaluationPlan:
    """Validated, immutable description of an evaluation run."""

    dataset: EvaluationDataset
    evaluation_type: str
    k_values: tuple[int, ...]
    strategy: str
    min_similarity: float | None
    filters: RetrievalFilters | None
    use_ragas: bool
    reranker: str = "none"
    hybrid_candidate_k: int = 20
    rrf_k: int = 60
    rerank_candidate_k: int = 20

    @property
    def fetch_k(self) -> int:
        return max(self.k_values)


def _retrieved_keys(sample: EvaluationSample, outcome: RetrievalOutcome) -> list[str]:
    if sample.label_mode == "chunk":
        return [str(hit.chunk.id) for hit in outcome.results]
    if sample.relevant_document_ids:
        return [str(hit.document_id) for hit in outcome.results]
    return [hit.document_filename for hit in outcome.results]


def _retrieval_entry(
    sample: EvaluationSample, outcome: RetrievalOutcome, k_values: Sequence[int]
) -> tuple[dict[str, Any], dict[str, dict[str, float | None]]]:
    retrieved_keys = _retrieved_keys(sample, outcome)
    relevant = list(sample.relevant_keys())
    metrics = {str(k): compute_retrieval_metrics(retrieved_keys, relevant, k) for k in k_values}
    entry: dict[str, Any] = {
        "id": sample.id,
        "question": sample.question,
        "label_mode": sample.label_mode,
        "document_label_field": sample.document_label_field(),
        "relevant": relevant,
        "retrieved": [
            {
                "rank": rank,
                "chunk_id": str(hit.chunk.id),
                "document_id": str(hit.document_id),
                "filename": hit.document_filename,
                "score": hit.score,
                "score_type": score_type_for(hit.retrieval_source),
                "distance": hit.distance,
                "rerank_score": hit.rerank_score,
                "retrieval_source": hit.retrieval_source,
            }
            for rank, hit in enumerate(outcome.results, start=1)
        ],
        "metrics": metrics,
        "retrieval_latency_ms": outcome.latency_ms,
    }
    return entry, metrics


def _generation_entry(
    sample: EvaluationSample, chat: ChatOutcome, *, sample_latency_ms: float
) -> dict[str, Any]:
    return {
        "id": sample.id,
        "question": sample.question,
        "expected_answer": sample.expected_answer,
        "answer": chat.answer,
        "abstained": chat.abstained,
        "abstention_reason": chat.abstention_reason,
        "citations": [
            {
                "source_number": citation.source_number,
                "chunk_id": str(citation.chunk_id),
                "document_id": str(citation.document_id),
                "filename": citation.filename,
                "page": citation.page,
                "section": citation.section,
            }
            for citation in chat.citations
        ],
        "invalid_citations": list(chat.invalid_citations),
        "sources": [
            {
                "rank": rank,
                "chunk_id": str(hit.chunk.id),
                "document_id": str(hit.document_id),
                "filename": hit.document_filename,
                "score": hit.score,
                "score_type": score_type_for(hit.retrieval_source),
                "distance": hit.distance,
                "rerank_score": hit.rerank_score,
                "retrieval_source": hit.retrieval_source,
            }
            for rank, hit in enumerate(chat.sources, start=1)
        ],
        "generation": {
            "provider": chat.generation.provider,
            "model": chat.generation.model,
            "called": chat.generation.called,
            "latency_ms": chat.generation.latency_ms,
            "prompt_tokens": chat.generation.prompt_tokens,
            "completion_tokens": chat.generation.completion_tokens,
        },
        "total_latency_ms": sample_latency_ms,
    }


def _aggregate_retrieval(
    per_query_metrics: Sequence[dict[str, dict[str, float | None]]],
    k_values: Sequence[int],
) -> dict[str, dict[str, dict[str, Any]]]:
    aggregate: dict[str, dict[str, dict[str, Any]]] = {}
    for k in k_values:
        key = str(k)
        aggregate[key] = {
            metric: aggregate_metric([metrics[key][metric] for metrics in per_query_metrics])
            for metric in METRIC_NAMES
        }
    return aggregate


def _ragas_failure_message(results: Mapping[str, Any]) -> str | None:
    generation = results.get("generation")
    if not isinstance(generation, Mapping):
        return None
    ragas = generation.get("ragas")
    if not isinstance(ragas, Mapping) or ragas.get("reason") != "ragas_failed":
        return None
    error = ragas.get("error")
    return error if isinstance(error, str) and error else "RAGAS evaluation failed"


def _serialize_filters(filters: RetrievalFilters | None) -> dict[str, Any] | None:
    if filters is None:
        return None
    payload: dict[str, Any] = {}
    if filters.document_ids:
        payload["document_ids"] = [str(value) for value in filters.document_ids]
    if filters.filenames:
        payload["filenames"] = list(filters.filenames)
    if filters.metadata:
        payload["metadata"] = dict(filters.metadata)
    return payload or None


class EvaluationService:
    """Plans and executes evaluation runs and persists results in evaluation_runs."""

    def __init__(
        self,
        *,
        settings: Settings,
        embedding_provider: EmbeddingProvider,
        llm_provider: LLMProvider,
        ragas_adapter: RagasAdapter | None = None,
        dataset_dir: Path | None = None,
    ) -> None:
        self.settings = settings
        self.embedding_provider = embedding_provider
        self.llm_provider = llm_provider
        self.ragas_adapter = ragas_adapter
        self.dataset_dir = dataset_dir or settings.evaluation_dataset_path

    def retrieval_service(self) -> RetrievalService:
        return RetrievalService(settings=self.settings, embedding_provider=self.embedding_provider)

    def chat_service(self) -> ChatService:
        return ChatService(
            settings=self.settings,
            retrieval_service=self.retrieval_service(),
            llm_provider=self.llm_provider,
        )

    def _resolve_k_values(self, k_values: Sequence[int] | None) -> tuple[int, ...]:
        max_k = self.settings.retrieval_max_top_k
        if k_values is None:
            values = [value for value in DEFAULT_K_VALUES if value <= max_k] or [1]
        else:
            values = list(k_values)
        if not values:
            raise AppValidationError("k_values must contain at least one value")
        if len(values) > MAX_K_VALUES:
            raise AppValidationError(f"k_values accepts at most {MAX_K_VALUES} values")
        for value in values:
            if not isinstance(value, int) or isinstance(value, bool) or value < 1 or value > max_k:
                raise AppValidationError(f"k_values entries must be between 1 and {max_k}")
        return tuple(sorted(set(values)))

    def plan_run(
        self,
        *,
        dataset: str,
        evaluation_type: str = "retrieval",
        k_values: Sequence[int] | None = None,
        strategy: str | None = None,
        min_similarity: float | None | _Unset = UNSET,
        filters: RetrievalFilters | None = None,
        use_ragas: bool = False,
        reranker: str | None = None,
    ) -> EvaluationPlan:
        """Validate a run request against settings and the dataset before queueing."""
        if evaluation_type not in EVALUATION_TYPES:
            raise AppValidationError("evaluation_type must be one of: retrieval, generation, both")
        resolved_k = self._resolve_k_values(k_values)
        dataset_obj = load_dataset_by_name(
            dataset,
            directory=self.dataset_dir,
            max_queries=self.settings.evaluation_max_queries,
        )
        retrieval_service = self.retrieval_service()
        resolved_strategy = self.settings.retrieval_strategy if strategy is None else strategy
        if not isinstance(resolved_strategy, str) or resolved_strategy not in (
            "vector",
            "hybrid",
        ):
            raise AppValidationError(f"Unsupported retrieval strategy: {resolved_strategy}")
        effective_min_similarity = retrieval_service.resolve_min_similarity(min_similarity)
        resolved_reranker = retrieval_service.resolve_reranker(reranker).name
        needs_generation = evaluation_type in ("generation", "both")
        if needs_generation or use_ragas:
            missing = [
                sample.id for sample in dataset_obj.samples if not sample.expected_answer.strip()
            ]
            if missing:
                raise AppValidationError(
                    "Generation evaluation requires expected_answer for every query"
                )
        if use_ragas:
            if not needs_generation:
                raise AppValidationError(
                    "RAGAS metrics require evaluation_type 'generation' or 'both'"
                )
            if self.ragas_adapter is None or not self.ragas_adapter.is_available:
                raise AppValidationError(
                    "RAGAS evaluation is not configured; install the optional 'ragas' extra "
                    "and provide evaluator LLM and embeddings wrappers"
                )
        return EvaluationPlan(
            dataset=dataset_obj,
            evaluation_type=evaluation_type,
            k_values=resolved_k,
            strategy=resolved_strategy,
            min_similarity=effective_min_similarity,
            filters=filters,
            use_ragas=use_ragas,
            reranker=resolved_reranker,
            hybrid_candidate_k=self.settings.hybrid_candidate_k,
            rrf_k=self.settings.rrf_k,
            rerank_candidate_k=self.settings.rerank_candidate_k,
        )

    def _build_config(self, plan: EvaluationPlan, *, now: datetime) -> dict[str, Any]:
        ragas_config: dict[str, Any] = {"requested": plan.use_ragas}
        if plan.use_ragas and self.ragas_adapter is not None:
            ragas_config.update(self.ragas_adapter.provenance())
        return {
            "dataset": plan.dataset.summary(),
            "evaluation_type": plan.evaluation_type,
            "k_values": list(plan.k_values),
            "retrieval": {
                "strategy": plan.strategy,
                "top_k": plan.fetch_k,
                "min_similarity": plan.min_similarity,
                "filters": _serialize_filters(plan.filters),
                "reranker": plan.reranker,
                "hybrid_candidate_k": plan.hybrid_candidate_k,
                "rrf_k": plan.rrf_k,
                "rerank_candidate_k": plan.rerank_candidate_k,
                "embedding_provider": self.embedding_provider.name,
                "embedding_model": self.embedding_provider.model,
                "embedding_dimension": self.embedding_provider.dimension,
            },
            "chunking": {
                "strategy": self.settings.chunk_strategy,
                "chunk_size": self.settings.chunk_size,
                "chunk_overlap": self.settings.chunk_overlap,
                "tokenizer": TOKENIZER_NAME,
            },
            "generation": {
                "provider": self.llm_provider.name,
                "model": self.llm_provider.model,
                "prompt_version": PROMPT_VERSION,
                "temperature": self.settings.llm_temperature,
                "max_tokens": self.settings.llm_max_tokens,
            },
            "ragas": ragas_config,
            "timestamp": now.isoformat(),
        }

    def create_run(self, repo: Repository, plan: EvaluationPlan) -> EvaluationRunRecord:
        now = datetime.now(tz=UTC)
        run = EvaluationRunRecord(
            id=uuid.uuid4(),
            status="running",
            dataset_name=plan.dataset.name,
            dataset_version=plan.dataset.version,
            config=self._build_config(plan, now=now),
            created_at=now,
        )
        return repo.add_evaluation_run(run)

    def get_run(self, repo: Repository, run_id: uuid.UUID) -> EvaluationRunRecord:
        run = repo.get_evaluation_run(run_id)
        if run is None:
            raise NotFoundError("Evaluation run not found")
        return run

    def execute_run(
        self, repo: Repository, run_id: uuid.UUID, plan: EvaluationPlan
    ) -> EvaluationRunRecord | None:
        """Execute a queued plan and persist completed/failed status.

        Failures are recorded on the run with a safe error message; unexpected
        exception details are never exposed or stored.
        """
        started = time.perf_counter()
        try:
            run = repo.get_evaluation_run(run_id)
            if run is None:
                return None
            if run.status != "running":
                logger.info(
                    "Evaluation run %s is already %s; skipping execution", run_id, run.status
                )
                return run
            results = self._evaluate(repo, run_id=run_id, plan=plan)
            results["total_latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
            ragas_failure = _ragas_failure_message(results)
            status = "failed" if ragas_failure else "completed"
            report = render_report_markdown(
                run_id=str(run_id),
                status=status,
                dataset_name=plan.dataset.name,
                dataset_version=plan.dataset.version,
                config=run.config,
                results=results,
            )
            return repo.update_evaluation_run(
                run_id,
                status=status,
                results=results,
                report_markdown=report,
                error_message=ragas_failure,
                completed_at=datetime.now(tz=UTC),
            )
        except Exception as exc:  # noqa: BLE001 - recorded on the run
            if isinstance(exc, RAGForgeError):
                safe_message = exc.message
                logger.warning("Evaluation run %s failed: %s", run_id, safe_message)
            else:
                safe_message = "Evaluation failed due to an internal error"
                logger.error(
                    "Evaluation run %s failed unexpectedly (%s)", run_id, type(exc).__name__
                )
            return repo.update_evaluation_run(
                run_id,
                status="failed",
                results=None,
                report_markdown=None,
                error_message=safe_message,
                completed_at=datetime.now(tz=UTC),
            )

    def _evaluate(
        self, repo: Repository, *, run_id: uuid.UUID, plan: EvaluationPlan
    ) -> dict[str, Any]:
        retrieval_service = self.retrieval_service()
        chat_service = self.chat_service()
        retrieval_per_query: list[dict[str, Any]] = []
        retrieval_metrics: list[dict[str, dict[str, float | None]]] = []
        generation_per_query: list[dict[str, Any]] = []
        ragas_samples: list[RagasSample] = []
        ragas_skipped: list[str] = []

        for sample in plan.dataset.samples:
            if plan.evaluation_type in ("retrieval", "both"):
                outcome = retrieval_service.search(
                    repo,
                    sample.question,
                    top_k=plan.fetch_k,
                    filters=plan.filters,
                    strategy=plan.strategy,
                    min_similarity=plan.min_similarity,
                    hybrid_candidate_k=plan.hybrid_candidate_k,
                    rrf_k=plan.rrf_k,
                    reranker=plan.reranker,
                )
                entry, metrics = _retrieval_entry(sample, outcome, plan.k_values)
                retrieval_per_query.append(entry)
                retrieval_metrics.append(metrics)
                if plan.evaluation_type == "retrieval":
                    continue
                chat = chat_service.answer_from_retrieval(outcome)
                sample_latency_ms = round(outcome.latency_ms + chat.total_latency_ms, 2)
            else:
                chat = chat_service.answer(
                    repo,
                    sample.question,
                    top_k=plan.fetch_k,
                    filters=plan.filters,
                    strategy=plan.strategy,
                    min_similarity=plan.min_similarity,
                    hybrid_candidate_k=plan.hybrid_candidate_k,
                    rrf_k=plan.rrf_k,
                    reranker=plan.reranker,
                )
                sample_latency_ms = chat.total_latency_ms

            generation_per_query.append(
                _generation_entry(sample, chat, sample_latency_ms=sample_latency_ms)
            )
            if plan.use_ragas:
                if not chat.sources:
                    # Abstentions with zero retrieved contexts are skipped for RAGAS:
                    # LLM-judged context metrics require evidence contexts to score.
                    ragas_skipped.append(sample.id)
                else:
                    ragas_samples.append(
                        RagasSample(
                            sample_id=sample.id,
                            user_input=sample.question,
                            response=chat.answer,
                            retrieved_contexts=tuple(hit.chunk.content for hit in chat.sources),
                            reference=sample.expected_answer,
                        )
                    )

        results: dict[str, Any] = {
            "run_id": str(run_id),
            "dataset": plan.dataset.summary(),
            "evaluation_type": plan.evaluation_type,
            "metrics_kind": {},
            "retrieval": None,
            "generation": None,
        }
        if plan.evaluation_type in ("retrieval", "both"):
            label_modes: dict[str, int] = {}
            for sample in plan.dataset.samples:
                label_modes[sample.label_mode] = label_modes.get(sample.label_mode, 0) + 1
            results["retrieval"] = {
                "metrics_kind": "deterministic",
                "label_modes": label_modes,
                "k_values": list(plan.k_values),
                "aggregate": _aggregate_retrieval(retrieval_metrics, plan.k_values),
                "per_query": retrieval_per_query,
            }
            results["metrics_kind"]["retrieval"] = "deterministic"
        if plan.evaluation_type in ("generation", "both"):
            results["generation"] = self._generation_section(
                generation_per_query,
                ragas_samples=ragas_samples,
                ragas_skipped=ragas_skipped,
                plan=plan,
            )
            results["metrics_kind"]["generation_deterministic"] = "deterministic"
            if results["generation"]["ragas"].get("evaluated"):
                results["metrics_kind"]["generation_ragas"] = "llm_judged"
        return results

    def _generation_section(
        self,
        per_query: Sequence[dict[str, Any]],
        *,
        ragas_samples: Sequence[RagasSample],
        ragas_skipped: Sequence[str],
        plan: EvaluationPlan,
    ) -> dict[str, Any]:
        total = len(per_query)
        abstained = sum(1 for entry in per_query if entry["abstained"])
        answered = [entry for entry in per_query if not entry["abstained"]]
        avg_citations = (
            round(sum(len(entry["citations"]) for entry in answered) / len(answered), 6)
            if answered
            else None
        )
        deterministic = {
            "metrics_kind": "deterministic",
            "samples": total,
            "abstained_samples": abstained,
            "abstention_rate": round(abstained / total, 6) if total else 0.0,
            "answered_samples": len(answered),
            "llm_calls": sum(1 for entry in per_query if entry["generation"]["called"]),
            "samples_with_invalid_citations": sum(
                1 for entry in per_query if entry["invalid_citations"]
            ),
            "invalid_citation_markers": sum(len(entry["invalid_citations"]) for entry in per_query),
            "avg_citations_per_answer": avg_citations,
            "avg_total_latency_ms": (
                round(sum(entry["total_latency_ms"] for entry in per_query) / total, 2)
                if total
                else 0.0
            ),
        }
        if plan.use_ragas:
            if self.ragas_adapter is None:  # pragma: no cover - guarded by plan_run
                raise AppValidationError("RAGAS evaluation is not configured")
            base: dict[str, Any] = {
                "evaluated": False,
                "metrics_kind": "llm_judged",
                "adapter": "ragas",
                "provenance": self.ragas_adapter.provenance(),
                "skipped_sample_ids": list(ragas_skipped),
                "skipped_count": len(ragas_skipped),
            }
            if not ragas_samples:
                ragas = {**base, "reason": "no_samples_with_retrieved_contexts"}
            else:
                try:
                    outcome = self.ragas_adapter.evaluate(ragas_samples)
                except RAGForgeError as exc:
                    logger.warning("RAGAS evaluation failed: %s", exc.message)
                    ragas = {**base, "reason": "ragas_failed", "error": exc.message}
                except Exception as exc:  # noqa: BLE001 - judge failure must stay safe
                    logger.error("RAGAS evaluation failed unexpectedly (%s)", type(exc).__name__)
                    ragas = {
                        **base,
                        "reason": "ragas_failed",
                        "error": "RAGAS evaluation failed due to an internal error",
                    }
                else:
                    notes = (
                        "LLM-judged metrics; scores depend on the evaluator model and are "
                        "not deterministic."
                    )
                    if ragas_skipped:
                        notes += (
                            " Samples without retrieved contexts were skipped"
                            f" ({len(ragas_skipped)})."
                        )
                    ragas = {
                        **base,
                        "evaluated": True,
                        "adapter": outcome.adapter,
                        "metric_names": list(outcome.metric_names),
                        "scores": dict(outcome.scores),
                        "per_sample": [dict(row) for row in outcome.per_sample],
                        "notes": notes,
                    }
        else:
            ragas = {"evaluated": False, "metrics_kind": "llm_judged", "reason": "not_requested"}
        return {
            "deterministic": deterministic,
            "ragas": ragas,
            "per_query": [dict(entry) for entry in per_query],
        }
