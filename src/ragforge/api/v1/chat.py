"""Grounded RAG chat route with validated citations and abstention."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from ragforge.api.deps import get_repository
from ragforge.api.schemas.chat import (
    ChatCitationResponse,
    ChatQueryRequest,
    ChatQueryResponse,
    ChatSourceResponse,
    GenerationInfoResponse,
    RetrievalInfoResponse,
)
from ragforge.db.records import RetrievedChunk
from ragforge.db.repository import Repository
from ragforge.generation.service import ChatOutcome, ChatService
from ragforge.retrieval.service import UNSET, RetrievalService, score_type_for

router = APIRouter(prefix="/chat", tags=["chat"])


def get_chat_service(request: Request) -> ChatService:
    settings = request.app.state.settings
    return ChatService(
        settings=settings,
        retrieval_service=RetrievalService(
            settings=settings,
            embedding_provider=request.app.state.embedding_provider,
        ),
        llm_provider=request.app.state.llm_provider,
    )


def _optional_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _optional_str(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _heading_path(value: Any) -> list[str]:
    if isinstance(value, list | tuple):
        return [str(item) for item in value if isinstance(item, str)]
    return []


def _source_to_response(number: int, hit: RetrievedChunk) -> ChatSourceResponse:
    metadata = hit.chunk.metadata
    return ChatSourceResponse(
        source_number=number,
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


def _outcome_to_response(outcome: ChatOutcome) -> ChatQueryResponse:
    retrieval = outcome.retrieval
    return ChatQueryResponse(
        query=outcome.query,
        answer=outcome.answer,
        abstained=outcome.abstained,
        abstention_reason=outcome.abstention_reason,
        citations=[
            ChatCitationResponse(
                source_number=citation.source_number,
                chunk_id=citation.chunk_id,
                document_id=citation.document_id,
                filename=citation.filename,
                chunk_index=citation.chunk_index,
                page=citation.page,
                section=citation.section,
                score=citation.score,
                score_type=citation.score_type,
                rerank_score=citation.rerank_score,
                retrieval_source=citation.retrieval_source,
            )
            for citation in outcome.citations
        ],
        invalid_citations=list(outcome.invalid_citations),
        sources=[
            _source_to_response(number, hit) for number, hit in enumerate(outcome.sources, start=1)
        ],
        retrieval=RetrievalInfoResponse(
            strategy=retrieval.strategy,
            top_k=retrieval.top_k,
            reranker=retrieval.reranker,
            rerank_candidate_k=retrieval.rerank_candidate_k,
            hybrid_candidate_k=retrieval.hybrid_candidate_k,
            rrf_k=retrieval.rrf_k,
            embedding_model=retrieval.embedding_model,
            embedding_dimension=retrieval.embedding_dimension,
            min_similarity=retrieval.min_similarity,
            latency_ms=retrieval.latency_ms,
            sources_retrieved=len(retrieval.results),
        ),
        generation=GenerationInfoResponse(
            provider=outcome.generation.provider,
            model=outcome.generation.model,
            called=outcome.generation.called,
            latency_ms=outcome.generation.latency_ms,
            prompt_tokens=outcome.generation.prompt_tokens,
            completion_tokens=outcome.generation.completion_tokens,
        ),
        total_latency_ms=outcome.total_latency_ms,
    )


@router.post(
    "/query",
    response_model=ChatQueryResponse,
    summary="Answer a question with grounded citations or abstain",
    description=(
        "Retrieves chunks, builds a delimited untrusted-evidence prompt, calls "
        "the configured LLM, and validates [n] citation markers against the "
        "retrieved sources. If no sources are retrieved the LLM is not called; "
        "if no valid citation remains the answer fails closed to abstention."
    ),
)
def chat_query(
    body: ChatQueryRequest,
    repo: Repository = Depends(get_repository),
    service: ChatService = Depends(get_chat_service),
) -> ChatQueryResponse:
    filters = body.filters.to_domain() if body.filters is not None else None
    min_similarity: Any = (
        body.min_similarity if "min_similarity" in body.model_fields_set else UNSET
    )
    outcome = service.answer(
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
    return _outcome_to_response(outcome)
