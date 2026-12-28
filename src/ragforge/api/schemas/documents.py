"""Pydantic schemas for API requests and responses."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    filename: str
    content_type: str
    size_bytes: int
    checksum_sha256: str
    status: str
    error_message: str | None = None
    parser_version: str | None = None
    chunk_strategy: str | None = None
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    embedding_provider: str | None = None
    embedding_model: str | None = None
    embedding_dimension: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime
    ingested_at: datetime | None = None


class UploadResponse(BaseModel):
    document: DocumentResponse
    duplicate: bool


class DocumentStatusResponse(BaseModel):
    document_id: UUID
    status: str
    error_message: str | None = None
    chunk_count: int = 0
    embedding_model: str | None = None
    embedding_dimension: int | None = None
    parser_version: str | None = None
    updated_at: datetime
    ingested_at: datetime | None = None


class DocumentListResponse(BaseModel):
    items: list[DocumentResponse]
    total: int
    limit: int
    offset: int


class ChunkingPreviewRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2_000_000)
    chunk_size: int | None = Field(default=None, ge=20, le=4000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=2000)
    strategy: Literal["recursive"] = "recursive"


class PreviewChunk(BaseModel):
    index: int
    content: str
    token_count: int
    metadata: dict[str, Any]


class ChunkingPreviewResponse(BaseModel):
    strategy: str
    chunk_size: int
    chunk_overlap: int
    tokenizer: str
    total_chunks: int
    total_tokens: int
    chunks: list[PreviewChunk]


class EmbeddingTestResponse(BaseModel):
    provider: str
    model: str
    dimension: int
    sample_token_count: int
    latency_ms: float


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: Any = None
    request_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
