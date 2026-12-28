"""Retrieval-only search route (does not call an LLM)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from ragforge.api.deps import get_repository
from ragforge.api.schemas.retrieval import (
    RetrievalResultResponse,
    RetrievalSearchRequest,
    RetrievalSearchResponse,
)
from ragforge.db.records import RetrievedChunk
from ragforge.db.repository import Repository
from ragforge.retrieval.service import UNSET, RetrievalService, score_type_for

router = APIRouter(prefix="/retrieval", tags=["retrieval"])


def get_retrieval_service(request: Request) -> RetrievalService:
    return RetrievalService(
        settings=request.app.state.settings,
        embedding_provider=request.app.state.embedding_provider,
    )


def _optional_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _optional_str(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _heading_path(value: Any) -> list[str]:
    if isinstance(value, list | tuple):
        return [str(item) for item in value if isinstance(item, str)]
    return []


def _result_to_response(hit: RetrievedChunk) -> RetrievalResultResponse:
    metadata = hit.chunk.metadata
    return RetrievalResultResponse(
        chunk_id=hit.chunk.id,
        document_id=hit.document_id,
        filename=hit.document_filename,
        chunk_index=hit.chunk.chunk_index,
        content=hit.chunk.content,
        token_count=hit.chunk.token_count,
        score=hit.score,
        score_type=score_type_for(hit.retrieval_source),
        distance=hit.distance,
        rerank_score=hit.rerank_score,
        retrieval_source=hit.retrieval_source,
        page=_optional_int(metadata.get("page")),
        section=_optional_str(metadata.get("section")),
        heading_path=_heading_path(metadata.get("heading_path")),
        chunk_metadata=dict(metadata),
        document_metadata=dict(hit.document_metadata),
    )


@router.post(
    "/search",
    response_model=RetrievalSearchResponse,
    summary="Retrieve chunks without calling an LLM",
    description=(
        "Embeds the query and searches indexed chunks. Vector score is cosine "
        "similarity (1 - cosine distance); distance is also returned. Hybrid "
        "score is Reciprocal Rank Fusion (rrf_score) over vector and lexical "
        "candidates and is not comparable to cosine similarity. Optional "
        "reranking reorders candidates and reports rerank_score. Filters are "
        "applied inside the database query for every leg. Both vector and "
        "lexical candidates are restricted to indexed chunks embedded with the "
        "configured model and dimension."
    ),
)
def retrieval_search(
    body: RetrievalSearchRequest,
    repo: Repository = Depends(get_repository),
    service: RetrievalService = Depends(get_retrieval_service),
) -> RetrievalSearchResponse:
    filters = body.filters.to_domain() if body.filters is not None else None
    min_similarity: Any = (
        body.min_similarity if "min_similarity" in body.model_fields_set else UNSET
    )
    outcome = service.search(
        repo,
        body.query,
        top_k=body.top_k,
        filters=filters,
        strategy=body.strategy,
        min_similarity=min_similarity,
        hybrid_candidate_k=body.hybrid_candidate_k,
        rrf_k=body.rrf_k,
        reranker=body.reranker,
    )
    return RetrievalSearchResponse(
        query=outcome.query,
        strategy=outcome.strategy,
        top_k=outcome.top_k,
        reranker=outcome.reranker,
        rerank_candidate_k=outcome.rerank_candidate_k,
        hybrid_candidate_k=outcome.hybrid_candidate_k,
        rrf_k=outcome.rrf_k,
        embedding_model=outcome.embedding_model,
        embedding_dimension=outcome.embedding_dimension,
        min_similarity=outcome.min_similarity,
        latency_ms=outcome.latency_ms,
        total=len(outcome.results),
        results=[_result_to_response(hit) for hit in outcome.results],
    )
