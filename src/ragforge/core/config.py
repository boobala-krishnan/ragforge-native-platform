"""Application configuration for RAGForge.

All runtime settings are loaded from environment variables prefixed with
``RAGFORGE_`` (and an optional local ``.env`` file). Secrets are kept out of
source control; see ``.env.example`` for placeholder values.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validated application settings."""

    model_config = SettingsConfigDict(
        env_prefix="RAGFORGE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "RAGForge"
    environment: Literal["development", "test", "production"] = "development"
    debug: bool = False
    api_prefix: str = "/api/v1"
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"
    log_format: Literal["console", "json"] = "console"

    # Database
    database_url: str = "postgresql+psycopg://ragforge:ragforge@localhost:5432/ragforge"
    db_connect_timeout_seconds: int = Field(default=5, ge=1, le=60)
    db_statement_timeout_ms: int = Field(default=15_000, ge=100, le=600_000)
    # SQLAlchemy QueuePool settings. Capacity is pool_size + max_overflow
    # (default 20 connections) and waiting for a connection is bounded by
    # pool_timeout_seconds; tune alongside max_concurrent_requests.
    db_pool_size: int = Field(default=10, ge=1, le=100)
    db_max_overflow: int = Field(default=10, ge=0, le=200)
    db_pool_timeout_seconds: float = Field(default=10.0, gt=0, le=300)

    # Document storage and upload limits
    storage_dir: Path = Path("data/uploads")
    max_upload_bytes: int = Field(default=20 * 1024 * 1024, ge=1024)
    # Pre-parse request body limits: multipart gets upload limit + overhead for
    # headers/boundaries; JSON and other bodies get a separate cap.
    multipart_overhead_bytes: int = Field(default=1024 * 1024, ge=0, le=16 * 1024 * 1024)
    max_json_body_bytes: int = Field(default=8 * 1024 * 1024, ge=1024, le=100 * 1024 * 1024)
    # Total time allowed for a bounded request body to arrive (seconds).
    # 0 disables the application-level deadline; reverse proxies should still
    # enforce their own read/idle timeouts.
    request_body_timeout_seconds: float = Field(default=30.0, ge=0, le=3600)
    # Cached readiness DB probe result lifetime (seconds; 0 always re-checks).
    readiness_cache_seconds: float = Field(default=1.0, ge=0, le=60)
    max_preview_chars: int = Field(default=200_000, ge=1_000)
    max_document_chars: int = Field(default=2_000_000, ge=1_000)
    max_pdf_pages: int = Field(default=2_000, ge=1)
    max_docx_uncompressed_bytes: int = Field(default=200 * 1024 * 1024, ge=1_000_000)
    max_docx_entries: int = Field(default=2_000, ge=1)
    max_csv_rows: int = Field(default=100_000, ge=1)
    max_csv_field_chars: int = Field(default=1_000_000, ge=100)
    max_chunks_per_document: int = Field(default=20_000, ge=1)
    # Advisory thread-based parser timeout (hard isolation would require a
    # process pool; a timed-out parse thread continues until it finishes).
    parser_timeout_seconds: float = Field(default=30.0, gt=0, le=600)

    # In-process request/job guards (single-process MVP; not a distributed
    # limiter). request_rate_limit_per_minute=0 disables request rate limiting.
    request_rate_limit_per_minute: int = Field(default=240, ge=0, le=100_000)
    request_rate_limit_burst: int = Field(default=120, ge=1, le=100_000)
    # Global request rate cap (0 disables); bounds aggregate load across peers.
    request_global_rate_limit_per_minute: int = Field(default=1200, ge=0, le=1_000_000)
    request_global_rate_limit_burst: int = Field(default=300, ge=1, le=100_000)
    max_concurrent_requests: int = Field(default=64, ge=1, le=1024)
    max_concurrent_ingestions: int = Field(default=2, ge=1, le=64)
    max_concurrent_evaluations: int = Field(default=1, ge=1, le=32)
    ingestion_max_pending: int = Field(default=8, ge=1, le=1000)
    evaluation_max_pending: int = Field(default=8, ge=1, le=1000)
    background_queue_timeout_seconds: float = Field(default=30.0, ge=0, le=300)
    reap_stale_tasks_on_startup: bool = True

    # Embeddings
    embedding_provider: Literal["fake", "openai"] = "fake"
    embedding_model: str | None = None
    embedding_dimension: int = Field(default=1536, ge=1, le=8192)
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_api_key: SecretStr | None = None
    embedding_batch_size: int = Field(default=64, ge=1, le=2048)
    embedding_timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    embedding_max_retries: int = Field(default=3, ge=0, le=10)

    # Generation
    llm_provider: Literal["fake", "openai"] = "fake"
    llm_model: str | None = None
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: SecretStr | None = None
    llm_timeout_seconds: float = Field(default=60.0, gt=0, le=600)
    llm_max_retries: int = Field(default=3, ge=0, le=10)
    llm_max_tokens: int = Field(default=700, ge=1, le=16_384)
    llm_temperature: float = Field(default=0.0, ge=0, le=2)

    # Chunking defaults (tokens, approximate tokenizer)
    chunk_size: int = Field(default=400, ge=20, le=4000)
    chunk_overlap: int = Field(default=60, ge=0, le=2000)
    chunk_strategy: Literal["recursive"] = "recursive"

    # Retrieval defaults
    retrieval_top_k: int = Field(default=5, ge=1, le=50)
    retrieval_max_top_k: int = Field(default=50, ge=1, le=200)
    retrieval_strategy: Literal["vector", "hybrid"] = "vector"
    retrieval_min_similarity: float | None = Field(default=None, ge=-1.0, le=1.0)
    hybrid_candidate_k: int = Field(default=20, ge=1, le=200)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    retrieval_reranker: Literal["none", "lexical"] = "none"
    rerank_candidate_k: int = Field(default=20, ge=1, le=200)

    # API security (optional API key; MVP is not hardened for public exposure)
    api_key: SecretStr | None = None

    # Evaluation
    evaluation_dataset_dir: Path = Path("evaluation/datasets")
    evaluation_max_queries: int = Field(default=200, ge=1, le=10_000)

    @field_validator(
        "embedding_model",
        "llm_model",
        "embedding_api_key",
        "llm_api_key",
        "api_key",
        "retrieval_min_similarity",
        mode="before",
    )
    @classmethod
    def _blank_to_none(cls, value: object) -> object:
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.retrieval_top_k > self.retrieval_max_top_k:
            raise ValueError("retrieval_top_k must not exceed retrieval_max_top_k")
        if self.environment == "production" and self.api_key is None:
            raise ValueError("RAGFORGE_API_KEY is required when RAGFORGE_ENVIRONMENT=production")
        if self.api_key is not None:
            raw_api_key = self.api_key.get_secret_value()
            if not raw_api_key.isascii():
                raise ValueError("RAGFORGE_API_KEY must contain only ASCII characters")
            if any(ord(ch) < 33 or ord(ch) == 127 for ch in raw_api_key):
                raise ValueError(
                    "RAGFORGE_API_KEY must not contain whitespace or control characters"
                )
        return self

    @property
    def embedding_model_name(self) -> str:
        if self.embedding_model:
            return self.embedding_model
        if self.embedding_provider == "openai":
            return "text-embedding-3-small"
        return "fake-hash-v1"

    @property
    def llm_model_name(self) -> str:
        if self.llm_model:
            return self.llm_model
        if self.llm_provider == "openai":
            return "gpt-4o-mini"
        return "fake-grounded-v1"

    @property
    def storage_path(self) -> Path:
        return self.storage_dir.resolve()

    @property
    def evaluation_dataset_path(self) -> Path:
        return self.evaluation_dataset_dir.resolve()


@lru_cache
def get_settings() -> Settings:
    """Return cached process settings."""
    return Settings()
