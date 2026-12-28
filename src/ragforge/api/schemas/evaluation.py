"""Pydantic schemas for evaluation run requests and results."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from ragforge.api.schemas.retrieval import RetrievalFilterRequest

_DATASET_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$")


class EvaluationRunRequest(BaseModel):
    dataset: str = Field(min_length=1, max_length=100)
    evaluation_type: Literal["retrieval", "generation", "both"] = "retrieval"
    k_values: list[int] | None = Field(default=None, min_length=1, max_length=10)
    strategy: Literal["vector", "hybrid"] | None = None
    min_similarity: float | None = Field(default=None, ge=-1.0, le=1.0)
    reranker: Literal["none", "lexical"] | None = None
    filters: RetrievalFilterRequest | None = None
    use_ragas: bool = False

    @field_validator("dataset")
    @classmethod
    def _validate_dataset(cls, value: str) -> str:
        cleaned = value.strip()
        if not _DATASET_NAME_RE.fullmatch(cleaned):
            raise ValueError(
                "dataset must start with a letter/digit and contain only "
                "letters, digits, '.', '_' or '-'"
            )
        return cleaned

    @field_validator("k_values")
    @classmethod
    def _validate_k_values(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        for item in value:
            if item < 1 or item > 200:
                raise ValueError("k_values entries must be between 1 and 200")
        return value


class DatasetInfoResponse(BaseModel):
    name: str
    version: str
    description: str = ""
    source_format: str = "json"
    sample_count: int
    sha256: str = ""


class EvaluationRunAcceptedResponse(BaseModel):
    run_id: UUID
    status: str
    dataset: DatasetInfoResponse
    evaluation_type: str
    created_at: datetime


class EvaluationRunResponse(BaseModel):
    run_id: UUID
    status: str
    dataset_name: str
    dataset_version: str
    evaluation_type: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    results: dict[str, Any] | None = None
    report_markdown: str | None = None
    error_message: str | None = None
    created_at: datetime
    completed_at: datetime | None = None
