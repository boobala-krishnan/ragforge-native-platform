"""SQLAlchemy implementation of the repository contract."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, func, literal_column, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ragforge.core.errors import ConflictError
from ragforge.db.models import ChunkModel, DocumentModel, EvaluationRunModel
from ragforge.db.records import (
    ChunkRecord,
    DocumentRecord,
    EvaluationRunRecord,
    RetrievedChunk,
)
from ragforge.db.repository import RetrievalFilters

_DOCUMENT_FIELDS = {
    "filename",
    "content_type",
    "size_bytes",
    "checksum_sha256",
    "storage_key",
    "status",
    "error_message",
    "parser_version",
    "chunk_strategy",
    "chunk_size",
    "chunk_overlap",
    "embedding_provider",
    "embedding_model",
    "embedding_dimension",
    "ingest_claim_token",
    "ingested_at",
}
_EVALUATION_FIELDS = {
    "status",
    "dataset_name",
    "dataset_version",
    "config",
    "results",
    "report_markdown",
    "error_message",
    "completed_at",
}


def _document_to_record(model: DocumentModel) -> DocumentRecord:
    return DocumentRecord(
        id=model.id,
        filename=model.filename,
        content_type=model.content_type,
        size_bytes=model.size_bytes,
        checksum_sha256=model.checksum_sha256,
        storage_key=model.storage_key,
        status=model.status,
        error_message=model.error_message,
        parser_version=model.parser_version,
        chunk_strategy=model.chunk_strategy,
        chunk_size=model.chunk_size,
        chunk_overlap=model.chunk_overlap,
        embedding_provider=model.embedding_provider,
        embedding_model=model.embedding_model,
        embedding_dimension=model.embedding_dimension,
        ingest_claim_token=model.ingest_claim_token,
        metadata=dict(model.document_metadata or {}),
        created_at=model.created_at,
        updated_at=model.updated_at,
        ingested_at=model.ingested_at,
    )


def _chunk_to_record(model: ChunkModel) -> ChunkRecord:
    embedding = list(model.embedding) if model.embedding is not None else None
    return ChunkRecord(
        id=model.id,
        document_id=model.document_id,
        chunk_index=model.chunk_index,
        content=model.content,
        token_count=model.token_count,
        metadata=dict(model.chunk_metadata or {}),
        embedding=embedding,
        embedding_provider=model.embedding_provider,
        embedding_model=model.embedding_model,
        embedding_dimension=model.embedding_dimension,
        created_at=model.created_at,
    )


def _evaluation_to_record(model: EvaluationRunModel) -> EvaluationRunRecord:
    return EvaluationRunRecord(
        id=model.id,
        status=model.status,
        dataset_name=model.dataset_name,
        dataset_version=model.dataset_version,
        config=dict(model.config or {}),
        results=dict(model.results) if model.results is not None else None,
        report_markdown=model.report_markdown,
        error_message=model.error_message,
        created_at=model.created_at,
        completed_at=model.completed_at,
    )


class SqlAlchemyRepository:
    """Repository backed by PostgreSQL + pgvector."""

    def __init__(self, session: Session) -> None:
        self.session = session

    # --- Documents -----------------------------------------------------
    def add_document(self, document: DocumentRecord) -> DocumentRecord:
        model = DocumentModel(
            id=document.id,
            filename=document.filename,
            content_type=document.content_type,
            size_bytes=document.size_bytes,
            checksum_sha256=document.checksum_sha256,
            storage_key=document.storage_key,
            status=document.status,
            error_message=document.error_message,
            parser_version=document.parser_version,
            chunk_strategy=document.chunk_strategy,
            chunk_size=document.chunk_size,
            chunk_overlap=document.chunk_overlap,
            embedding_provider=document.embedding_provider,
            embedding_model=document.embedding_model,
            embedding_dimension=document.embedding_dimension,
            ingest_claim_token=document.ingest_claim_token,
            document_metadata=dict(document.metadata),
            created_at=document.created_at,
            updated_at=document.updated_at,
            ingested_at=document.ingested_at,
        )
        try:
            with self.session.begin_nested():
                self.session.add(model)
                self.session.flush()
        except IntegrityError as exc:
            raise ConflictError("A document with the same content checksum already exists") from exc
        return _document_to_record(model)

    def get_document(self, document_id: uuid.UUID) -> DocumentRecord | None:
        model = self.session.get(DocumentModel, document_id)
        return _document_to_record(model) if model else None

    def get_document_by_checksum(self, checksum_sha256: str) -> DocumentRecord | None:
        model = self.session.scalar(
            select(DocumentModel).where(DocumentModel.checksum_sha256 == checksum_sha256)
        )
        return _document_to_record(model) if model else None

    def list_documents(self, *, limit: int, offset: int) -> tuple[list[DocumentRecord], int]:
        total = self.session.scalar(select(func.count()).select_from(DocumentModel)) or 0
        models = self.session.scalars(
            select(DocumentModel)
            .order_by(DocumentModel.created_at.desc(), DocumentModel.id.desc())
            .offset(offset)
            .limit(limit)
        ).all()
        return [_document_to_record(model) for model in models], int(total)

    def count_documents_by_status(
        self,
        statuses: Sequence[str],
        *,
        exclude_document_id: uuid.UUID | None = None,
    ) -> int:
        if not statuses:
            return 0
        stmt = (
            select(func.count())
            .select_from(DocumentModel)
            .where(DocumentModel.status.in_(tuple(statuses)))
        )
        if exclude_document_id is not None:
            stmt = stmt.where(DocumentModel.id != exclude_document_id)
        return int(self.session.scalar(stmt) or 0)

    def update_document(self, document_id: uuid.UUID, **fields: Any) -> DocumentRecord | None:
        model = self.session.get(DocumentModel, document_id)
        if model is None:
            return None
        for key, value in fields.items():
            if key == "metadata":
                model.document_metadata = value
            elif key in _DOCUMENT_FIELDS:
                setattr(model, key, value)
            else:
                raise ValueError(f"Unsupported document field: {key}")
        model.updated_at = datetime.now(tz=UTC)
        self.session.flush()
        return _document_to_record(model)

    def update_document_if_status(
        self, document_id: uuid.UUID, *, expected_status: str, **fields: Any
    ) -> DocumentRecord | None:
        """Atomically update a document only when its current status matches."""
        values: dict[str, Any] = {}
        for key, value in fields.items():
            if key == "metadata":
                values["document_metadata"] = value
            elif key in _DOCUMENT_FIELDS:
                values[key] = value
            else:
                raise ValueError(f"Unsupported document field: {key}")
        values["updated_at"] = datetime.now(tz=UTC)
        result = self.session.execute(
            update(DocumentModel)
            .where(
                DocumentModel.id == document_id,
                DocumentModel.status == expected_status,
            )
            .values(**values)
        )
        if result.rowcount == 0:
            return None
        model = self.session.get(DocumentModel, document_id, populate_existing=True)
        return _document_to_record(model) if model else None

    def claim_document_for_ingestion(
        self, document_id: uuid.UUID, *, claim_token: str
    ) -> DocumentRecord | None:
        """Atomically claim a queued document for one ingestion task."""
        result = self.session.execute(
            update(DocumentModel)
            .where(
                DocumentModel.id == document_id,
                DocumentModel.status == "queued",
                DocumentModel.ingest_claim_token == claim_token,
            )
            .values(
                status="processing",
                error_message=None,
                updated_at=datetime.now(tz=UTC),
            )
        )
        if result.rowcount == 0:
            return None
        model = self.session.get(DocumentModel, document_id, populate_existing=True)
        return _document_to_record(model) if model else None

    def update_document_if_claim(
        self,
        document_id: uuid.UUID,
        *,
        claim_token: str,
        expected_status: str,
        **fields: Any,
    ) -> DocumentRecord | None:
        """Atomically update a document only while it still belongs to this claim."""
        values: dict[str, Any] = {}
        for key, value in fields.items():
            if key == "metadata":
                values["document_metadata"] = value
            elif key in _DOCUMENT_FIELDS:
                values[key] = value
            else:
                raise ValueError(f"Unsupported document field: {key}")
        values["updated_at"] = datetime.now(tz=UTC)
        result = self.session.execute(
            update(DocumentModel)
            .where(
                DocumentModel.id == document_id,
                DocumentModel.status == expected_status,
                DocumentModel.ingest_claim_token == claim_token,
            )
            .values(**values)
        )
        if result.rowcount == 0:
            return None
        model = self.session.get(DocumentModel, document_id, populate_existing=True)
        return _document_to_record(model) if model else None

    def complete_ingestion(
        self,
        document_id: uuid.UUID,
        *,
        claim_token: str | None,
        chunks: list[ChunkRecord],
        **fields: Any,
    ) -> DocumentRecord | None:
        """Atomically mark indexed + replace chunks, guarded by claim/status.

        The document UPDATE takes the row lock and checks the claim token before
        any chunk mutation, so a stale task can never leave its chunks behind if
        a newer requeue/ingestion owns the document. A savepoint guarantees that
        a chunk-write failure rolls back the status change as well.
        """
        values: dict[str, Any] = {}
        for key, value in fields.items():
            if key == "metadata":
                values["document_metadata"] = value
            elif key in _DOCUMENT_FIELDS:
                values[key] = value
            else:
                raise ValueError(f"Unsupported document field: {key}")
        values["updated_at"] = datetime.now(tz=UTC)
        conditions = [
            DocumentModel.id == document_id,
            DocumentModel.status == "processing",
        ]
        if claim_token is not None:
            conditions.append(DocumentModel.ingest_claim_token == claim_token)
        with self.session.begin_nested():
            result = self.session.execute(update(DocumentModel).where(*conditions).values(**values))
            if result.rowcount == 0:
                return None
            self.replace_chunks(document_id, chunks)
        model = self.session.get(DocumentModel, document_id, populate_existing=True)
        return _document_to_record(model) if model else None

    def mark_stale_documents_failed(self, *, error_message: str) -> int:
        result = self.session.execute(
            update(DocumentModel)
            .where(DocumentModel.status.in_(("queued", "processing")))
            .values(
                status="failed",
                error_message=error_message,
                ingest_claim_token=None,
                updated_at=datetime.now(tz=UTC),
            )
        )
        return int(result.rowcount or 0)

    def delete_document(self, document_id: uuid.UUID) -> bool:
        model = self.session.get(DocumentModel, document_id)
        if model is None:
            return False
        self.session.delete(model)
        self.session.flush()
        return True

    # --- Chunks --------------------------------------------------------
    def replace_chunks(self, document_id: uuid.UUID, chunks: list[ChunkRecord]) -> None:
        self.session.execute(delete(ChunkModel).where(ChunkModel.document_id == document_id))
        self.session.flush()
        models = [
            ChunkModel(
                id=chunk.id,
                document_id=document_id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                token_count=chunk.token_count,
                chunk_metadata=dict(chunk.metadata),
                embedding=chunk.embedding,
                embedding_provider=chunk.embedding_provider,
                embedding_model=chunk.embedding_model,
                embedding_dimension=chunk.embedding_dimension,
                created_at=chunk.created_at,
            )
            for chunk in chunks
        ]
        self.session.add_all(models)
        self.session.flush()

    def delete_chunks(self, document_id: uuid.UUID) -> None:
        self.session.execute(delete(ChunkModel).where(ChunkModel.document_id == document_id))
        self.session.flush()

    def list_chunks(self, document_id: uuid.UUID) -> list[ChunkRecord]:
        models = self.session.scalars(
            select(ChunkModel)
            .where(ChunkModel.document_id == document_id)
            .order_by(ChunkModel.chunk_index.asc())
        ).all()
        return [_chunk_to_record(model) for model in models]

    # --- Retrieval -----------------------------------------------------
    @staticmethod
    def _apply_filters(stmt: Any, filters: RetrievalFilters | None) -> Any:
        if filters is None:
            return stmt
        if filters.document_ids:
            stmt = stmt.where(DocumentModel.id.in_(filters.document_ids))
        if filters.filenames:
            stmt = stmt.where(DocumentModel.filename.in_(filters.filenames))
        if filters.metadata:
            stmt = stmt.where(ChunkModel.chunk_metadata.contains(filters.metadata))
        return stmt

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
        distance = ChunkModel.embedding.cosine_distance(embedding).label("distance")
        stmt = (
            select(ChunkModel, DocumentModel, distance)
            .join(DocumentModel, ChunkModel.document_id == DocumentModel.id)
            .where(
                ChunkModel.embedding.is_not(None),
                ChunkModel.embedding_model == embedding_model,
                ChunkModel.embedding_dimension == embedding_dimension,
                DocumentModel.status == "indexed",
            )
        )
        stmt = self._apply_filters(stmt, filters)
        if min_similarity is not None:
            stmt = stmt.where(distance <= (1.0 - min_similarity))
        stmt = stmt.order_by(distance.asc(), ChunkModel.id.asc()).limit(top_k)
        rows = self.session.execute(stmt).all()
        results: list[RetrievedChunk] = []
        for chunk_model, document_model, raw_distance in rows:
            dist = float(raw_distance)
            results.append(
                RetrievedChunk(
                    chunk=_chunk_to_record(chunk_model),
                    score=1.0 - dist,
                    distance=dist,
                    document_id=document_model.id,
                    document_filename=document_model.filename,
                    document_metadata=dict(document_model.document_metadata or {}),
                    retrieval_source="vector",
                )
            )
        return results

    def lexical_search(
        self,
        query: str,
        *,
        embedding_model: str,
        embedding_dimension: int,
        top_k: int,
        filters: RetrievalFilters | None = None,
    ) -> list[RetrievedChunk]:
        # Raw ``'simple'`` literal so the expression matches the GIN index on
        # ``to_tsvector('simple', content)`` created in migration 0002.
        tsquery = func.websearch_to_tsquery(literal_column("'simple'"), query)
        document = func.to_tsvector(literal_column("'simple'"), ChunkModel.content)
        rank = func.ts_rank_cd(document, tsquery).label("rank")
        stmt = (
            select(ChunkModel, DocumentModel, rank)
            .join(DocumentModel, ChunkModel.document_id == DocumentModel.id)
            .where(
                document.op("@@")(tsquery),
                ChunkModel.embedding.is_not(None),
                ChunkModel.embedding_model == embedding_model,
                ChunkModel.embedding_dimension == embedding_dimension,
                DocumentModel.status == "indexed",
            )
        )
        stmt = self._apply_filters(stmt, filters)
        stmt = stmt.order_by(rank.desc(), ChunkModel.id.asc()).limit(top_k)
        rows = self.session.execute(stmt).all()
        return [
            RetrievedChunk(
                chunk=_chunk_to_record(chunk_model),
                score=float(raw_rank),
                document_id=document_model.id,
                document_filename=document_model.filename,
                document_metadata=dict(document_model.document_metadata or {}),
                retrieval_source="lexical",
            )
            for chunk_model, document_model, raw_rank in rows
        ]

    # --- Evaluation ----------------------------------------------------
    def add_evaluation_run(self, run: EvaluationRunRecord) -> EvaluationRunRecord:
        model = EvaluationRunModel(
            id=run.id,
            status=run.status,
            dataset_name=run.dataset_name,
            dataset_version=run.dataset_version,
            config=dict(run.config),
            results=run.results,
            report_markdown=run.report_markdown,
            error_message=run.error_message,
            created_at=run.created_at,
            completed_at=run.completed_at,
        )
        self.session.add(model)
        self.session.flush()
        return _evaluation_to_record(model)

    def update_evaluation_run(self, run_id: uuid.UUID, **fields: Any) -> EvaluationRunRecord | None:
        model = self.session.get(EvaluationRunModel, run_id)
        if model is None:
            return None
        for key, value in fields.items():
            if key not in _EVALUATION_FIELDS:
                raise ValueError(f"Unsupported evaluation field: {key}")
            setattr(model, key, value)
        self.session.flush()
        return _evaluation_to_record(model)

    def get_evaluation_run(self, run_id: uuid.UUID) -> EvaluationRunRecord | None:
        model = self.session.get(EvaluationRunModel, run_id)
        return _evaluation_to_record(model) if model else None

    def count_evaluation_runs_by_status(self, status: str) -> int:
        total = self.session.scalar(
            select(func.count())
            .select_from(EvaluationRunModel)
            .where(EvaluationRunModel.status == status)
        )
        return int(total or 0)

    def mark_stale_evaluations_failed(self, *, error_message: str) -> int:
        result = self.session.execute(
            update(EvaluationRunModel)
            .where(EvaluationRunModel.status == "running")
            .values(
                status="failed",
                results=None,
                report_markdown=None,
                error_message=error_message,
                completed_at=datetime.now(tz=UTC),
            )
        )
        return int(result.rowcount or 0)
