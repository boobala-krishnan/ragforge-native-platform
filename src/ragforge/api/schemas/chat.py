"""Pydantic schemas for grounded chat requests and responses."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

from ragforge.api.schemas.retrieval import RetrievalSearchRequest


class ChatQueryRequest(RetrievalSearchRequest):
    """Same retrieval controls as /retrieval/search, plus grounded generation."""


class ChatCitationResponse(BaseModel):
    source_number: int
    chunk_id: UUID
    document_id: UUID
    filename: str
    chunk_index: int
    page: int | None = None
    section: str | None = None
    score: float
    score_type: str
    rerank_score: float | None = None
    retrieval_source: str


class ChatSourceResponse(BaseModel):
    source_number: int
    chunk_id: UUID
    document_id: UUID
    filename: str
    chunk_index: int
    content: str
    token_count: int
    score: float
    score_type: str
    distance: float | None = None
    rerank_score: float | None = None
    retrieval_source: str
    page: int | None = None
    section: str | None = None
    heading_path: list[str] = Field(default_factory=list)
    chunk_metadata: dict[str, Any] = Field(default_factory=dict)
    document_metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalInfoResponse(BaseModel):
    strategy: str
    top_k: int
    reranker: str = "none"
    rerank_candidate_k: int = 20
    hybrid_candidate_k: int | None = None
    rrf_k: int | None = None
    embedding_model: str
    embedding_dimension: int
    min_similarity: float | None = None
    latency_ms: float
    sources_retrieved: int


class GenerationInfoResponse(BaseModel):
    provider: str
    model: str
    called: bool
    latency_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class ChatQueryResponse(BaseModel):
    query: str
    answer: str
    abstained: bool
    abstention_reason: str | None = None
    citations: list[ChatCitationResponse]
    invalid_citations: list[int]
    sources: list[ChatSourceResponse]
    retrieval: RetrievalInfoResponse
    generation: GenerationInfoResponse
    total_latency_ms: float
