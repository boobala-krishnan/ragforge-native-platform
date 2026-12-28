"""Repository contract shared by SQLAlchemy and in-memory implementations."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ragforge.db.records import (
    ChunkRecord,
    DocumentRecord,
    EvaluationRunRecord,
    RetrievedChunk,
)


@dataclass(slots=True)
class RetrievalFilters:
    """Metadata filters applied inside the database query."""

    document_ids: list[uuid.UUID] | None = None
    filenames: list[str] | None = None
    metadata: dict[str, Any] | None = None


@runtime_checkable
class Repository(Protocol):
    def add_document(self, document: DocumentRecord) -> DocumentRecord: ...

    def get_document(self, document_id: uuid.UUID) -> DocumentRecord | None: ...

    def get_document_by_checksum(self, checksum_sha256: str) -> DocumentRecord | None: ...

    def list_documents(self, *, limit: int, offset: int) -> tuple[list[DocumentRecord], int]: ...

    def count_documents_by_status(
        self,
        statuses: Sequence[str],
        *,
        exclude_document_id: uuid.UUID | None = None,
    ) -> int: ...

    def update_document(self, document_id: uuid.UUID, **fields: Any) -> DocumentRecord | None: ...

    def update_document_if_status(
        self, document_id: uuid.UUID, *, expected_status: str, **fields: Any
    ) -> DocumentRecord | None: ...

    def claim_document_for_ingestion(
        self, document_id: uuid.UUID, *, claim_token: str
    ) -> DocumentRecord | None: ...

    def update_document_if_claim(
        self,
        document_id: uuid.UUID,
        *,
        claim_token: str,
        expected_status: str,
        **fields: Any,
    ) -> DocumentRecord | None: ...

    def complete_ingestion(
        self,
        document_id: uuid.UUID,
        *,
        claim_token: str | None,
        chunks: list[ChunkRecord],
        **fields: Any,
    ) -> DocumentRecord | None:
        """Atomically mark a processing document indexed and replace its chunks.

        Returns ``None`` without changing chunks when the document is not in
        ``processing`` state or the claim token no longer matches.
        """
        ...

    def mark_stale_documents_failed(self, *, error_message: str) -> int: ...

    def delete_document(self, document_id: uuid.UUID) -> bool: ...

    def replace_chunks(self, document_id: uuid.UUID, chunks: list[ChunkRecord]) -> None: ...

    def delete_chunks(self, document_id: uuid.UUID) -> None: ...

    def list_chunks(self, document_id: uuid.UUID) -> list[ChunkRecord]: ...

    def vector_search(
        self,
        embedding: list[float],
        *,
        embedding_model: str,
        embedding_dimension: int,
        top_k: int,
        filters: RetrievalFilters | None = None,
        min_similarity: float | None = None,
    ) -> list[RetrievedChunk]: ...

    def lexical_search(
        self,
        query: str,
        *,
        embedding_model: str,
        embedding_dimension: int,
        top_k: int,
        filters: RetrievalFilters | None = None,
    ) -> list[RetrievedChunk]: ...

    def add_evaluation_run(self, run: EvaluationRunRecord) -> EvaluationRunRecord: ...

    def update_evaluation_run(
        self, run_id: uuid.UUID, **fields: Any
    ) -> EvaluationRunRecord | None: ...

    def get_evaluation_run(self, run_id: uuid.UUID) -> EvaluationRunRecord | None: ...

    def count_evaluation_runs_by_status(self, status: str) -> int: ...

    def mark_stale_evaluations_failed(self, *, error_message: str) -> int: ...


@dataclass(slots=True)
class AllowedFilters:
    """Documented filter fields accepted from API clients."""

    document_ids: list[uuid.UUID] | None = None
    filenames: list[str] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
