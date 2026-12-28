"""Document upload/ingestion application service."""

from __future__ import annotations

import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from datetime import UTC, datetime
from threading import BoundedSemaphore

from ragforge.core.config import Settings
from ragforge.core.errors import ConflictError, IngestionError, NotFoundError, RAGForgeError
from ragforge.core.storage import LocalStorage
from ragforge.db.records import ChunkRecord, DocumentRecord
from ragforge.db.repository import Repository
from ragforge.embeddings.base import EmbeddingProvider
from ragforge.ingestion.chunking import ChunkConfig, RecursiveChunker
from ragforge.ingestion.parsers import parse_document
from ragforge.ingestion.validation import ValidatedUpload, validate_upload

logger = logging.getLogger(__name__)

# Advisory parser isolation: parsing runs on a small bounded worker pool with a
# configurable wait timeout. A timed-out thread cannot be killed (hard isolation
# would require a process pool) but it cannot block the request/background
# thread. Admission slots bound both active and waiting parse submissions (no
# unbounded executor queue retaining upload bytes); when every parser worker is
# occupied the submission fails fast instead of accumulating queued work.
_PARSER_MAX_WORKERS = 4
_PARSER_EXECUTOR = ThreadPoolExecutor(
    max_workers=_PARSER_MAX_WORKERS, thread_name_prefix="ragforge-parser"
)
_PARSER_SLOTS = BoundedSemaphore(_PARSER_MAX_WORKERS)


def _parse_on_worker(*, data: bytes, extension: str, filename: str, settings: Settings):
    try:
        return parse_document(data, extension, filename, settings)
    finally:
        # Released by the worker even after the caller's wait timed out, so a
        # hung parse keeps its slot occupied until the thread truly finishes.
        _PARSER_SLOTS.release()


def _parse_with_timeout(*, data: bytes, extension: str, filename: str, settings: Settings):
    if not _PARSER_SLOTS.acquire(blocking=False):
        raise IngestionError("Document parser is busy; retry later")
    try:
        future = _PARSER_EXECUTOR.submit(
            _parse_on_worker,
            data=data,
            extension=extension,
            filename=filename,
            settings=settings,
        )
    except Exception:
        _PARSER_SLOTS.release()
        raise
    try:
        return future.result(timeout=settings.parser_timeout_seconds)
    except FuturesTimeoutError as exc:
        if future.cancel():
            # The cancelled task never ran, so the worker wrapper will not
            # release its admission slot.
            _PARSER_SLOTS.release()
        raise IngestionError("Document parsing timed out") from exc


class DocumentService:
    def __init__(
        self,
        *,
        settings: Settings,
        embedding_provider: EmbeddingProvider,
        storage: LocalStorage,
    ) -> None:
        self.settings = settings
        self.embedding_provider = embedding_provider
        self.storage = storage

    def upload(
        self, repo: Repository, *, data: bytes, filename: str | None
    ) -> tuple[DocumentRecord, bool]:
        validated = validate_upload(data, filename, settings=self.settings)
        existing = repo.get_document_by_checksum(validated.checksum_sha256)
        if existing is not None:
            return existing, True

        storage_key = self.storage.save(data, validated.extension)
        document = DocumentRecord(
            id=uuid.uuid4(),
            filename=validated.filename,
            content_type=validated.content_type,
            size_bytes=validated.size_bytes,
            checksum_sha256=validated.checksum_sha256,
            storage_key=storage_key,
            status="uploaded",
        )
        try:
            created = repo.add_document(document)
        except ConflictError:
            self.storage.delete(storage_key)
            existing = repo.get_document_by_checksum(validated.checksum_sha256)
            if existing is not None:
                return existing, True
            raise
        except Exception:
            self.storage.delete(storage_key)
            raise
        return created, False

    def mark_queued(self, repo: Repository, document_id: uuid.UUID) -> DocumentRecord:
        document = repo.get_document(document_id)
        if document is None:
            raise NotFoundError("Document not found")
        # Re-queuing from any status (including "queued"/"processing") is
        # intentional: an in-process background task can be lost on restart,
        # and retrying this endpoint is the recovery path. Each requeue gets a
        # fresh claim token so duplicate/stale tasks cannot overwrite newer work.
        updated = repo.update_document(
            document_id,
            status="queued",
            error_message=None,
            ingest_claim_token=uuid.uuid4().hex,
        )
        assert updated is not None
        return updated

    def ingest(
        self,
        repo: Repository,
        document_id: uuid.UUID,
        *,
        claim_token: str | None = None,
    ) -> DocumentRecord | None:
        """Ingest one document.

        API/background paths always pass the document's current ``claim_token``
        so stale or duplicate tasks cannot mutate state. ``claim_token=None`` is
        the trusted direct-call path used by scripts and unit tests and must not
        be exposed as a client-selectable parameter.
        """
        document = repo.get_document(document_id)
        if document is None:
            return None
        try:
            if claim_token is not None:
                claimed = repo.claim_document_for_ingestion(document_id, claim_token=claim_token)
                if claimed is None:
                    logger.info(
                        "Skipping stale or duplicate ingestion task for document %s",
                        document_id,
                    )
                    return repo.get_document(document_id)
                document = claimed
            else:
                updated = repo.update_document(document_id, status="processing", error_message=None)
                document = updated or document
            validated = self._revalidate_stored(document)
            data = self.storage.read(document.storage_key)
            parsed = _parse_with_timeout(
                data=data,
                extension=validated.extension,
                filename=document.filename,
                settings=self.settings,
            )
            config = ChunkConfig(
                strategy=self.settings.chunk_strategy,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
            drafts = RecursiveChunker(config).chunk_document(parsed, source=document.filename)
            if not drafts:
                raise IngestionError("No extractable text found in document")
            if len(drafts) > self.settings.max_chunks_per_document:
                raise IngestionError("Document produces too many chunks")

            vectors = self.embedding_provider.embed([draft.content for draft in drafts])
            self.embedding_provider.validate_vectors(vectors, len(drafts))
            if self.embedding_provider.dimension != self.settings.embedding_dimension or any(
                len(vector) != self.settings.embedding_dimension for vector in vectors
            ):
                raise IngestionError(
                    "Embedding dimension does not match configured vector dimension"
                )

            chunks = [
                ChunkRecord(
                    id=uuid.uuid4(),
                    document_id=document_id,
                    chunk_index=draft.index,
                    content=draft.content,
                    token_count=draft.token_count,
                    metadata=draft.metadata,
                    embedding=vector,
                    embedding_provider=self.embedding_provider.name,
                    embedding_model=self.embedding_provider.model,
                    embedding_dimension=self.embedding_provider.dimension,
                )
                for draft, vector in zip(drafts, vectors, strict=True)
            ]
            metadata = dict(document.metadata)
            metadata["parser"] = parsed.parser_name
            metadata["parser_metadata"] = parsed.metadata
            metadata["chunk_count"] = len(chunks)
            metadata["tokenizer"] = drafts[0].metadata.get("tokenizer")
            success_fields = {
                "status": "indexed",
                "error_message": None,
                "parser_version": f"{parsed.parser_name}:{parsed.parser_version}",
                "chunk_strategy": config.strategy,
                "chunk_size": config.chunk_size,
                "chunk_overlap": config.chunk_overlap,
                "embedding_provider": self.embedding_provider.name,
                "embedding_model": self.embedding_provider.model,
                "embedding_dimension": self.embedding_provider.dimension,
                "metadata": metadata,
                "ingested_at": datetime.now(tz=UTC),
                "ingest_claim_token": None,
            }
            updated = repo.complete_ingestion(
                document_id, claim_token=claim_token, chunks=chunks, **success_fields
            )
            if updated is None:
                logger.info("Discarding superseded ingestion result for document %s", document_id)
                return repo.get_document(document_id)
            return updated
        except Exception as exc:  # noqa: BLE001 - failures recorded safely on document
            safe_message = (
                exc.message
                if isinstance(exc, RAGForgeError)
                else "Ingestion failed due to an internal error"
            )
            if isinstance(exc, RAGForgeError):
                logger.warning("Ingestion failed for document %s: %s", document_id, safe_message)
            else:
                logger.error(
                    "Unexpected ingestion failure for document %s (%s)",
                    document_id,
                    type(exc).__name__,
                )
            # Only fail the document if it is still in the processing state (and
            # still owned by this task's claim token when one was supplied). A
            # concurrent successful ingest or requeue must never be overwritten
            # by a stale failure.
            if claim_token is not None:
                failed = repo.update_document_if_claim(
                    document_id,
                    claim_token=claim_token,
                    expected_status="processing",
                    status="failed",
                    error_message=safe_message,
                    ingest_claim_token=None,
                )
            else:
                failed = repo.update_document_if_status(
                    document_id,
                    expected_status="processing",
                    status="failed",
                    error_message=safe_message,
                    ingest_claim_token=None,
                )
            if failed is not None:
                return failed
            return repo.get_document(document_id)

    def _revalidate_stored(self, document: DocumentRecord) -> ValidatedUpload:
        data = self.storage.read(document.storage_key)
        validated = validate_upload(data, document.filename, settings=self.settings)
        if validated.checksum_sha256 != document.checksum_sha256:
            raise IngestionError("Stored document checksum does not match registration")
        return validated

    def get_status(self, repo: Repository, document_id: uuid.UUID) -> tuple[DocumentRecord, int]:
        document = repo.get_document(document_id)
        if document is None:
            raise NotFoundError("Document not found")
        chunks = repo.list_chunks(document_id) if document.status == "indexed" else []
        return document, len(chunks)

    def list_documents(
        self, repo: Repository, *, limit: int, offset: int
    ) -> tuple[list[DocumentRecord], int]:
        return repo.list_documents(limit=limit, offset=offset)

    def delete_document(self, repo: Repository, document_id: uuid.UUID) -> str:
        """Delete the database document and return its storage key.

        Callers should invoke :meth:`delete_stored_file` only after the database
        transaction commits, so a failed commit cannot leave a live row pointing
        at a deleted file.
        """
        document = repo.get_document(document_id)
        if document is None:
            raise NotFoundError("Document not found")
        repo.delete_document(document_id)
        return document.storage_key

    def delete_stored_file(self, storage_key: str) -> None:
        """Best-effort blob cleanup after the database delete has committed."""
        try:
            self.storage.delete(storage_key)
        except Exception as exc:  # noqa: BLE001 - DB delete is authoritative
            logger.warning(
                "Could not delete stored file for a deleted document (%s)",
                type(exc).__name__,
            )
