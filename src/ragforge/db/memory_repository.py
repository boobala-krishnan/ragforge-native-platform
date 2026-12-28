"""In-memory repository for deterministic unit/API tests and offline demos.

It mirrors the SQLAlchemy repository contract, including SQL-side metadata
filtering semantics, embedding identity isolation, and cosine similarity
conversion. Its lexical search is a deliberate approximation of PostgreSQL
``websearch_to_tsquery``/``ts_rank_cd``: Unicode-aware casefolded alphanumeric
query tokens are matched with OR semantics and scored by the count of unique
matched tokens. It is NOT a substitute for PostgreSQL/pgvector integration tests.
"""

from __future__ import annotations

import copy
import math
import threading
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from ragforge.core.errors import ConflictError
from ragforge.db.records import (
    ChunkRecord,
    DocumentRecord,
    EvaluationRunRecord,
    RetrievedChunk,
)
from ragforge.db.repository import RetrievalFilters


def _tokens(text: str) -> list[str]:
    tokens: list[str] = []
    current: list[str] = []
    for char in text.casefold():
        if char.isalnum():
            current.append(char)
        elif current:
            tokens.append("".join(current))
            current.clear()
    if current:
        tokens.append("".join(current))
    return tokens


def _json_contains(value: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        if not isinstance(value, dict):
            return False
        return all(k in value and _json_contains(value[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        if not isinstance(value, list):
            return False
        return all(any(_json_contains(item, exp) for item in value) for exp in expected)
    return value == expected


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} != {len(b)}")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class InMemoryRepository:
    """Thread-safe in-memory implementation of the repository protocol."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._documents: dict[uuid.UUID, DocumentRecord] = {}
        self._chunks: dict[uuid.UUID, ChunkRecord] = {}
        self._evaluation_runs: dict[uuid.UUID, EvaluationRunRecord] = {}

    def add_document(self, document: DocumentRecord) -> DocumentRecord:
        with self._lock:
            if any(d.checksum_sha256 == document.checksum_sha256 for d in self._documents.values()):
                raise ConflictError("A document with the same content checksum already exists")
            self._documents[document.id] = copy.deepcopy(document)
            return copy.deepcopy(document)

    def get_document(self, document_id: uuid.UUID) -> DocumentRecord | None:
        with self._lock:
            doc = self._documents.get(document_id)
            return copy.deepcopy(doc) if doc else None

    def get_document_by_checksum(self, checksum_sha256: str) -> DocumentRecord | None:
        with self._lock:
            for doc in self._documents.values():
                if doc.checksum_sha256 == checksum_sha256:
                    return copy.deepcopy(doc)
            return None

    def list_documents(self, *, limit: int, offset: int) -> tuple[list[DocumentRecord], int]:
        with self._lock:
            ordered = sorted(
                self._documents.values(),
                key=lambda d: (d.created_at, str(d.id)),
                reverse=True,
            )
            total = len(ordered)
            page = ordered[offset : offset + limit]
            return [copy.deepcopy(d) for d in page], total

    def count_documents_by_status(
        self,
        statuses: Sequence[str],
        *,
        exclude_document_id: uuid.UUID | None = None,
    ) -> int:
        wanted = set(statuses)
        with self._lock:
            return sum(
                1
                for doc_id, doc in self._documents.items()
                if doc.status in wanted and doc_id != exclude_document_id
            )

    def update_document(self, document_id: uuid.UUID, **fields: Any) -> DocumentRecord | None:
        with self._lock:
            doc = self._documents.get(document_id)
            if doc is None:
                return None
            for key, value in fields.items():
                if not hasattr(doc, key):
                    raise ValueError(f"Unsupported document field: {key}")
                setattr(doc, key, copy.deepcopy(value) if key == "metadata" else value)
            doc.updated_at = datetime.now(tz=UTC)
            return copy.deepcopy(doc)

    def update_document_if_status(
        self, document_id: uuid.UUID, *, expected_status: str, **fields: Any
    ) -> DocumentRecord | None:
        with self._lock:
            doc = self._documents.get(document_id)
            if doc is None or doc.status != expected_status:
                return None
            return self.update_document(document_id, **fields)

    def claim_document_for_ingestion(
        self, document_id: uuid.UUID, *, claim_token: str
    ) -> DocumentRecord | None:
        with self._lock:
            doc = self._documents.get(document_id)
            if doc is None or doc.status != "queued" or doc.ingest_claim_token != claim_token:
                return None
            return self.update_document(document_id, status="processing", error_message=None)

    def update_document_if_claim(
        self,
        document_id: uuid.UUID,
        *,
        claim_token: str,
        expected_status: str,
        **fields: Any,
    ) -> DocumentRecord | None:
        with self._lock:
            doc = self._documents.get(document_id)
            if (
                doc is None
                or doc.status != expected_status
                or doc.ingest_claim_token != claim_token
            ):
                return None
            return self.update_document(document_id, **fields)

    def complete_ingestion(
        self,
        document_id: uuid.UUID,
        *,
        claim_token: str | None,
        chunks: list[ChunkRecord],
        **fields: Any,
    ) -> DocumentRecord | None:
        with self._lock:
            doc = self._documents.get(document_id)
            if doc is None or doc.status != "processing":
                return None
            if claim_token is not None and doc.ingest_claim_token != claim_token:
                return None
            if any(chunk.document_id != document_id for chunk in chunks):
                raise ValueError("Chunk document_id must match target document")
            for key in fields:
                if key != "metadata" and not hasattr(doc, key):
                    raise ValueError(f"Unsupported document field: {key}")
            self.replace_chunks(document_id, chunks)
            return self.update_document(document_id, **fields)

    def mark_stale_documents_failed(self, *, error_message: str) -> int:
        with self._lock:
            stale = [
                doc_id
                for doc_id, doc in self._documents.items()
                if doc.status in ("queued", "processing")
            ]
            for doc_id in stale:
                self.update_document(
                    doc_id,
                    status="failed",
                    error_message=error_message,
                    ingest_claim_token=None,
                )
            return len(stale)

    def delete_document(self, document_id: uuid.UUID) -> bool:
        with self._lock:
            if document_id not in self._documents:
                return False
            del self._documents[document_id]
            for chunk_id in [
                cid for cid, c in self._chunks.items() if c.document_id == document_id
            ]:
                del self._chunks[chunk_id]
            return True

    def replace_chunks(self, document_id: uuid.UUID, chunks: list[ChunkRecord]) -> None:
        with self._lock:
            for chunk_id in [
                cid for cid, c in self._chunks.items() if c.document_id == document_id
            ]:
                del self._chunks[chunk_id]
            for chunk in chunks:
                if chunk.document_id != document_id:
                    raise ValueError("Chunk document_id must match target document")
                self._chunks[chunk.id] = copy.deepcopy(chunk)

    def delete_chunks(self, document_id: uuid.UUID) -> None:
        with self._lock:
            for chunk_id in [
                cid for cid, c in self._chunks.items() if c.document_id == document_id
            ]:
                del self._chunks[chunk_id]

    def list_chunks(self, document_id: uuid.UUID) -> list[ChunkRecord]:
        with self._lock:
            chunks = [c for c in self._chunks.values() if c.document_id == document_id]
            chunks.sort(key=lambda c: c.chunk_index)
            return [copy.deepcopy(c) for c in chunks]

    def _filtered_chunks(
        self, filters: RetrievalFilters | None
    ) -> list[tuple[ChunkRecord, DocumentRecord]]:
        pairs: list[tuple[ChunkRecord, DocumentRecord]] = []
        for chunk in self._chunks.values():
            doc = self._documents.get(chunk.document_id)
            if doc is None or doc.status != "indexed":
                continue
            if filters is not None:
                if filters.document_ids and doc.id not in filters.document_ids:
                    continue
                if filters.filenames and doc.filename not in filters.filenames:
                    continue
                if filters.metadata and not _json_contains(chunk.metadata, filters.metadata):
                    continue
            pairs.append((chunk, doc))
        return pairs

    def vector_search(
        self,
        embedding: list[float],
        *,
        embedding_model: str,
        embedding_dimension: int,
        top_k: int,
        filters: RetrievalFilters | None = None,
        min_similarity: float | None = None,
    ) -> list[RetrievedChunk]:
        with self._lock:
            results: list[tuple[float, str, RetrievedChunk]] = []
            for chunk, doc in self._filtered_chunks(filters):
                if chunk.embedding is None:
                    continue
                if chunk.embedding_model != embedding_model:
                    continue
                if chunk.embedding_dimension != embedding_dimension:
                    continue
                if len(chunk.embedding) != len(embedding):
                    continue
                similarity = cosine_similarity(chunk.embedding, embedding)
                if min_similarity is not None and similarity < min_similarity:
                    continue
                results.append(
                    (
                        -similarity,
                        str(chunk.id),
                        RetrievedChunk(
                            chunk=copy.deepcopy(chunk),
                            score=similarity,
                            distance=1.0 - similarity,
                            document_id=doc.id,
                            document_filename=doc.filename,
                            document_metadata=copy.deepcopy(doc.metadata),
                            retrieval_source="vector",
                        ),
                    )
                )
            results.sort(key=lambda item: (item[0], item[1]))
            return [item[2] for item in results[:top_k]]

    def lexical_search(
        self,
        query: str,
        *,
        embedding_model: str,
        embedding_dimension: int,
        top_k: int,
        filters: RetrievalFilters | None = None,
    ) -> list[RetrievedChunk]:
        query_tokens = _tokens(query)
        if not query_tokens:
            return []
        unique_query = set(query_tokens)
        with self._lock:
            results: list[tuple[float, str, RetrievedChunk]] = []
            for chunk, doc in self._filtered_chunks(filters):
                if chunk.embedding is None:
                    continue
                if chunk.embedding_model != embedding_model:
                    continue
                if chunk.embedding_dimension != embedding_dimension:
                    continue
                doc_tokens = set(_tokens(chunk.content))
                matched = unique_query & doc_tokens
                if not matched:
                    continue
                score = float(len(matched))
                results.append(
                    (
                        -score,
                        str(chunk.id),
                        RetrievedChunk(
                            chunk=copy.deepcopy(chunk),
                            score=score,
                            document_id=doc.id,
                            document_filename=doc.filename,
                            document_metadata=copy.deepcopy(doc.metadata),
                            retrieval_source="lexical",
                        ),
                    )
                )
            results.sort(key=lambda item: (item[0], item[1]))
            return [item[2] for item in results[:top_k]]

    def add_evaluation_run(self, run: EvaluationRunRecord) -> EvaluationRunRecord:
        with self._lock:
            self._evaluation_runs[run.id] = copy.deepcopy(run)
            return copy.deepcopy(run)

    def update_evaluation_run(self, run_id: uuid.UUID, **fields: Any) -> EvaluationRunRecord | None:
        with self._lock:
            run = self._evaluation_runs.get(run_id)
            if run is None:
                return None
            for key, value in fields.items():
                if not hasattr(run, key):
                    raise ValueError(f"Unsupported evaluation field: {key}")
                setattr(run, key, copy.deepcopy(value))
            return copy.deepcopy(run)

    def get_evaluation_run(self, run_id: uuid.UUID) -> EvaluationRunRecord | None:
        with self._lock:
            run = self._evaluation_runs.get(run_id)
            return copy.deepcopy(run) if run else None

    def count_evaluation_runs_by_status(self, status: str) -> int:
        with self._lock:
            return sum(1 for run in self._evaluation_runs.values() if run.status == status)

    def mark_stale_evaluations_failed(self, *, error_message: str) -> int:
        with self._lock:
            stale = [
                run_id for run_id, run in self._evaluation_runs.items() if run.status == "running"
            ]
            for run_id in stale:
                self.update_evaluation_run(
                    run_id,
                    status="failed",
                    results=None,
                    report_markdown=None,
                    error_message=error_message,
                    completed_at=datetime.now(tz=UTC),
                )
            return len(stale)
