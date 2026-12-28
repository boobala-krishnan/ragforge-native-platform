"""Evaluation run and results routes."""

from __future__ import annotations

import threading
from typing import Any
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from fastapi import status as http_status

from ragforge.api.deps import get_repo_provider, get_repository
from ragforge.api.schemas.evaluation import (
    DatasetInfoResponse,
    EvaluationRunAcceptedResponse,
    EvaluationRunRequest,
    EvaluationRunResponse,
)
from ragforge.core.errors import RateLimitError
from ragforge.db.provider import RepositoryProvider
from ragforge.db.repository import Repository
from ragforge.evaluation.service import EvaluationService
from ragforge.retrieval.service import UNSET
from ragforge.services.tasks import run_evaluation_task_async

router = APIRouter(prefix="/evaluation", tags=["evaluation"])

# Serializes the pending-count check and run creation for this API process so
# concurrent submissions cannot all observe the same below-cap count. Like the
# other request/job guards this is in-process: multiple worker processes could
# still admit up to one extra pending run per process.
_EVALUATION_SUBMIT_LOCK = threading.Lock()


def get_evaluation_service(request: Request) -> EvaluationService:
    return EvaluationService(
        settings=request.app.state.settings,
        embedding_provider=request.app.state.embedding_provider,
        llm_provider=request.app.state.llm_provider,
        ragas_adapter=getattr(request.app.state, "ragas_adapter", None),
    )


@router.post(
    "/run",
    response_model=EvaluationRunAcceptedResponse,
    status_code=http_status.HTTP_202_ACCEPTED,
    summary="Queue an evaluation run over a versioned dataset",
    description=(
        "Validates the dataset and configuration, stores a running evaluation run, "
        "and executes it as a background task. Retrieval (deterministic metrics) "
        "and generation (deterministic citation/abstention signals plus optional "
        "RAGAS LLM-judged metrics) are reported in separate sections."
    ),
)
def run_evaluation(
    body: EvaluationRunRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    provider: RepositoryProvider = Depends(get_repo_provider),
    service: EvaluationService = Depends(get_evaluation_service),
) -> EvaluationRunAcceptedResponse:
    filters = body.filters.to_domain() if body.filters is not None else None
    min_similarity: Any = (
        body.min_similarity if "min_similarity" in body.model_fields_set else UNSET
    )
    plan = service.plan_run(
        dataset=body.dataset,
        evaluation_type=body.evaluation_type,
        k_values=body.k_values,
        strategy=body.strategy,
        min_similarity=min_similarity,
        filters=filters,
        use_ragas=body.use_ragas,
        reranker=body.reranker,
    )
    settings = request.app.state.settings
    with _EVALUATION_SUBMIT_LOCK, provider.session() as repo:
        pending = repo.count_evaluation_runs_by_status("running")
        if pending >= settings.evaluation_max_pending:
            raise RateLimitError("Too many evaluation runs are already pending; retry later")
        run = service.create_run(repo, plan)
    background_tasks.add_task(
        run_evaluation_task_async,
        repo_provider=provider,
        service=service,
        run_id=run.id,
        plan=plan,
        slots=request.app.state.evaluation_slots,
    )
    return EvaluationRunAcceptedResponse(
        run_id=run.id,
        status=run.status,
        dataset=DatasetInfoResponse.model_validate(plan.dataset.summary()),
        evaluation_type=plan.evaluation_type,
        created_at=run.created_at,
    )


@router.get(
    "/results/{run_id}",
    response_model=EvaluationRunResponse,
    summary="Retrieve evaluation run status, machine-readable results, and report",
)
def get_evaluation_results(
    run_id: UUID,
    repo: Repository = Depends(get_repository),
    service: EvaluationService = Depends(get_evaluation_service),
) -> EvaluationRunResponse:
    run = service.get_run(repo, run_id)
    raw_type = run.config.get("evaluation_type") if isinstance(run.config, dict) else None
    evaluation_type = raw_type if isinstance(raw_type, str) else None
    return EvaluationRunResponse(
        run_id=run.id,
        status=run.status,
        dataset_name=run.dataset_name,
        dataset_version=run.dataset_version,
        evaluation_type=evaluation_type,
        config=dict(run.config),
        results=run.results,
        report_markdown=run.report_markdown,
        error_message=run.error_message,
        created_at=run.created_at,
        completed_at=run.completed_at,
    )
