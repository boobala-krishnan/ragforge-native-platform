"""Pydantic schemas for retrieval requests and responses."""

from __future__ import annotations

import json
import re
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from ragforge.db.repository import RetrievalFilters

_METADATA_KEY_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_MAX_FILTER_KEYS = 20
_MAX_METADATA_VALUE_CHARS = 4096
_SCALAR_TYPES = (str, int, float, bool, type(None))


def _is_scalar(value: Any) -> bool:
    return isinstance(value, _SCALAR_TYPES)


class RetrievalFilterRequest(BaseModel):
    """Metadata filters applied inside the database query (never post-hoc)."""

    document_ids: list[UUID] | None = Field(default=None, min_length=1, max_length=100)
    filenames: list[str] | None = Field(default=None, min_length=1, max_length=100)
    metadata: dict[str, Any] | None = None

    @field_validator("filenames")
    @classmethod
    def _validate_filenames(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned: list[str] = []
        for filename in value:
            normalized = filename.strip()
            if not normalized or len(normalized) > 255:
                raise ValueError("Filter filenames must be 1-255 characters")
            if any(ord(ch) < 32 or ord(ch) == 127 for ch in normalized):
                raise ValueError("Filter filenames must not contain control characters")
            cleaned.append(normalized)
        return cleaned

    @field_validator("metadata")
    @classmethod
    def _validate_metadata(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        if len(value) > _MAX_FILTER_KEYS:
            raise ValueError(f"metadata filter accepts at most {_MAX_FILTER_KEYS} keys")
        for key, expected in value.items():
            if not _METADATA_KEY_RE.fullmatch(key):
                raise ValueError(f"Invalid metadata filter key: {key!r}")
            if isinstance(expected, list):
                if len(expected) > 50 or not all(_is_scalar(item) for item in expected):
                    raise ValueError("metadata filter list values must contain at most 50 scalars")
            elif not _is_scalar(expected):
                raise ValueError("metadata filter values must be JSON scalars or scalar lists")
            if len(json.dumps(expected, ensure_ascii=False)) > _MAX_METADATA_VALUE_CHARS:
                raise ValueError("metadata filter value is too large")
        return value

    def to_domain(self) -> RetrievalFilters | None:
        if not self.document_ids and not self.filenames and not self.metadata:
            return None
        return RetrievalFilters(
            document_ids=list(self.document_ids) if self.document_ids else None,
            filenames=list(self.filenames) if self.filenames else None,
            metadata=dict(self.metadata) if self.metadata else None,
        )


class RetrievalSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=200)
    strategy: Literal["vector", "hybrid"] | None = None
    min_similarity: float | None = Field(default=None, ge=-1.0, le=1.0)
    hybrid_candidate_k: int | None = Field(default=None, ge=1, le=200)
    rrf_k: int | None = Field(default=None, ge=1, le=1000)
    reranker: Literal["none", "lexical"] | None = None
    filters: RetrievalFilterRequest | None = None

    @field_validator("query")
    @classmethod
    def _validate_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Query must not be empty")
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
            raise ValueError("Query must not contain control characters")
        return cleaned


class RetrievalResultResponse(BaseModel):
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


class RetrievalSearchResponse(BaseModel):
    query: str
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
    total: int
    results: list[RetrievalResultResponse]
