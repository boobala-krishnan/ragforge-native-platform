"""Domain records passed between repositories and services.

These are plain dataclasses so services can be unit-tested with an in-memory
repository and never depend on SQLAlchemy session objects.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


def utcnow() -> datetime:
    return datetime.now(tz=UTC)


@dataclass(slots=True)
class DocumentRecord:
    id: uuid.UUID
    filename: str
    content_type: str
    size_bytes: int
    checksum_sha256: str
    storage_key: str
    status: str = "uploaded"
    error_message: str | None = None
    parser_version: str | None = None
    chunk_strategy: str | None = None
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    embedding_provider: str | None = None
    embedding_model: str | None = None
    embedding_dimension: int | None = None
    ingest_claim_token: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=utcnow)
    updated_at: datetime = field(default_factory=utcnow)
    ingested_at: datetime | None = None


@dataclass(slots=True)
class ChunkRecord:
    id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    content: str
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] | None = None
    embedding_provider: str | None = None
    embedding_model: str | None = None
    embedding_dimension: int | None = None
    created_at: datetime = field(default_factory=utcnow)


@dataclass(slots=True)
class RetrievedChunk:
    """A retrieval hit with explicit score semantics.

    ``score`` is cosine similarity in [-1, 1] for vector retrieval, the
    PostgreSQL full-text rank for lexical retrieval, or the Reciprocal Rank
    Fusion score for hybrid retrieval. ``retrieval_source`` records which one
    applies. When a reranker was applied, ``rerank_score`` holds its score
    (0..1 query-token coverage for the built-in lexical reranker) and results
    are ordered by that score; ``score`` keeps the base retrieval semantics.
    """

    chunk: ChunkRecord
    score: float
    document_id: uuid.UUID
    document_filename: str
    retrieval_source: str = "vector"
    distance: float | None = None
    document_metadata: dict[str, Any] = field(default_factory=dict)
    rerank_score: float | None = None


@dataclass(slots=True)
class EvaluationRunRecord:
    id: uuid.UUID
    status: str
    dataset_name: str
    dataset_version: str
    config: dict[str, Any] = field(default_factory=dict)
    results: dict[str, Any] | None = None
    report_markdown: str | None = None
    error_message: str | None = None
    created_at: datetime = field(default_factory=utcnow)
    completed_at: datetime | None = None
