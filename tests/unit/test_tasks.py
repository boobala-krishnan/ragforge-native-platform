from __future__ import annotations

import uuid
from datetime import UTC, datetime

from ragforge.db.memory_repository import InMemoryRepository
from ragforge.db.provider import MemoryRepositoryProvider
from ragforge.db.records import DocumentRecord, EvaluationRunRecord
from ragforge.services import tasks
from ragforge.services.documents import DocumentService
from tests.conftest import make_settings


def _repository_with_document(status: str) -> tuple[InMemoryRepository, uuid.UUID]:
    repository = InMemoryRepository()
    document_id = uuid.uuid4()
    repository.add_document(
        DocumentRecord(
            id=document_id,
            filename="doc.txt",
            content_type="text/plain",
            size_bytes=5,
            checksum_sha256="a" * 64,
            storage_key=f"{uuid.uuid4().hex}.txt",
            status=status,
        )
    )
    return repository, document_id


def test_ingestion_task_records_safe_failure_for_uncaught_error(monkeypatch, tmp_path) -> None:
    repository, document_id = _repository_with_document("queued")
    provider = MemoryRepositoryProvider(repository)
    settings = make_settings(storage_dir=tmp_path / "uploads")
    from ragforge.core.storage import LocalStorage
    from ragforge.embeddings.factory import build_embedding_provider

    def boom(self, repo, doc_id):
        raise RuntimeError("database DSN postgresql://user:supersecret@host/db")

    monkeypatch.setattr(DocumentService, "ingest", boom)
    tasks.run_ingestion_task(
        repo_provider=provider,
        settings=settings,
        embedding_provider=build_embedding_provider(settings),
        storage=LocalStorage(settings.storage_path),
        document_id=document_id,
    )
    stored = repository.get_document(document_id)
    assert stored is not None
    assert stored.status == "failed"
    assert stored.error_message == "Ingestion failed due to an internal error"
    assert "supersecret" not in (stored.error_message or "")


def test_record_ingestion_failure_does_not_overwrite_indexed_document() -> None:
    repository, document_id = _repository_with_document("indexed")
    provider = MemoryRepositoryProvider(repository)

    tasks._record_ingestion_failure(provider, document_id)

    stored = repository.get_document(document_id)
    assert stored is not None
    assert stored.status == "indexed"
    assert stored.error_message is None


def test_ingest_failure_does_not_overwrite_concurrently_indexed_document(
    monkeypatch, tmp_path
) -> None:
    from types import SimpleNamespace

    from ragforge.core.storage import LocalStorage
    from ragforge.embeddings.fake import FakeEmbeddingProvider
    from ragforge.services import documents as documents_module

    repository, document_id = _repository_with_document("processing")
    settings = make_settings(storage_dir=tmp_path / "uploads")
    storage = LocalStorage(settings.storage_path)
    document = repository.get_document(document_id)
    assert document is not None
    settings.storage_path.mkdir(parents=True, exist_ok=True)
    (settings.storage_path / document.storage_key).write_bytes(b"Recoverable ingestion text.")
    service = DocumentService(
        settings=settings,
        embedding_provider=FakeEmbeddingProvider(dimension=settings.embedding_dimension),
        storage=storage,
    )
    monkeypatch.setattr(
        DocumentService,
        "_revalidate_stored",
        lambda self, doc: SimpleNamespace(extension=".txt"),
    )

    def parse_and_lose_race(*_args, **_kwargs):
        # Simulate another task completing ingestion while this one is running.
        repository.update_document(document_id, status="indexed", error_message=None)
        raise RuntimeError("late failure from losing task")

    monkeypatch.setattr(documents_module, "parse_document", parse_and_lose_race)

    result = service.ingest(repository, document_id)

    assert result is not None
    assert result.status == "indexed"
    stored = repository.get_document(document_id)
    assert stored is not None
    assert stored.status == "indexed"
    assert stored.error_message is None


def _uploaded_service(tmp_path, **overrides):
    from ragforge.core.storage import LocalStorage
    from ragforge.embeddings.fake import FakeEmbeddingProvider

    settings = make_settings(storage_dir=tmp_path / "uploads", **overrides)
    storage = LocalStorage(settings.storage_path)
    service = DocumentService(
        settings=settings,
        embedding_provider=FakeEmbeddingProvider(dimension=settings.embedding_dimension),
        storage=storage,
    )
    return settings, storage, service


def test_claim_token_ingestion_completes_and_rejects_stale_duplicate(tmp_path) -> None:
    repository = InMemoryRepository()
    settings, storage, service = _uploaded_service(tmp_path)
    document, duplicate = service.upload(
        repository, data=b"Claim token ingestion text.", filename="claim.txt"
    )
    assert duplicate is False
    queued = service.mark_queued(repository, document.id)
    token = queued.ingest_claim_token
    assert token is not None and len(token) == 32

    indexed = service.ingest(repository, document.id, claim_token=token)
    assert indexed is not None
    assert indexed.status == "indexed"
    assert indexed.ingest_claim_token is None
    chunk_ids = [chunk.id for chunk in repository.list_chunks(document.id)]
    assert chunk_ids

    # A duplicate background task with the consumed claim is skipped cleanly.
    duplicate_result = service.ingest(repository, document.id, claim_token=token)
    assert duplicate_result is not None
    assert duplicate_result.status == "indexed"
    assert [chunk.id for chunk in repository.list_chunks(document.id)] == chunk_ids

    # Re-queueing rotates the token; the old token can no longer mutate state.
    requeued = service.mark_queued(repository, document.id)
    assert requeued.status == "queued"
    assert requeued.ingest_claim_token not in (None, token)
    stale = service.ingest(repository, document.id, claim_token=token)
    assert stale is not None
    assert stale.status == "queued"
    assert stale.ingest_claim_token == requeued.ingest_claim_token


def test_complete_ingestion_rejects_stale_claim_without_replacing_chunks() -> None:
    from ragforge.db.records import ChunkRecord

    repository = InMemoryRepository()
    document_id = uuid.uuid4()
    repository.add_document(
        DocumentRecord(
            id=document_id,
            filename="doc.txt",
            content_type="text/plain",
            size_bytes=5,
            checksum_sha256="b" * 64,
            storage_key=f"{uuid.uuid4().hex}.txt",
            status="indexed",
        )
    )
    existing = ChunkRecord(
        id=uuid.uuid4(),
        document_id=document_id,
        chunk_index=0,
        content="new indexed content",
        token_count=3,
        embedding=[1.0, 0.0],
        embedding_provider="fake",
        embedding_model="fake-hash-v1",
        embedding_dimension=2,
    )
    repository.replace_chunks(document_id, [existing])
    stale_chunk = ChunkRecord(
        id=uuid.uuid4(),
        document_id=document_id,
        chunk_index=0,
        content="stale content",
        token_count=2,
        embedding=[0.0, 1.0],
        embedding_provider="fake",
        embedding_model="fake-hash-v1",
        embedding_dimension=2,
    )
    result = repository.complete_ingestion(
        document_id,
        claim_token="old-token",
        chunks=[stale_chunk],
        status="indexed",
        ingest_claim_token=None,
    )
    assert result is None
    chunks = repository.list_chunks(document_id)
    assert [chunk.id for chunk in chunks] == [existing.id]
    assert chunks[0].content == "new indexed content"

    # A processing document owned by a newer claim is similarly protected.
    repository.update_document(document_id, status="processing", ingest_claim_token="new-token")
    result = repository.complete_ingestion(
        document_id,
        claim_token="old-token",
        chunks=[stale_chunk],
        status="indexed",
        ingest_claim_token=None,
    )
    assert result is None
    doc = repository.get_document(document_id)
    assert doc is not None
    assert doc.status == "processing"
    assert doc.ingest_claim_token == "new-token"
    assert [chunk.id for chunk in repository.list_chunks(document_id)] == [existing.id]


def test_parser_timeout_marks_document_failed_safely(monkeypatch, tmp_path) -> None:
    import time

    from ragforge.services import documents as documents_module

    repository = InMemoryRepository()
    settings, _storage, service = _uploaded_service(tmp_path, parser_timeout_seconds=0.05)
    document, _ = service.upload(repository, data=b"Parser timeout content.", filename="slow.txt")
    queued = service.mark_queued(repository, document.id)

    def slow_parse(*_args, **_kwargs):
        time.sleep(0.15)
        return None

    monkeypatch.setattr(documents_module, "parse_document", slow_parse)
    result = service.ingest(repository, document.id, claim_token=queued.ingest_claim_token)
    assert result is not None
    assert result.status == "failed"
    assert result.error_message == "Document parsing timed out"
    assert result.ingest_claim_token is None
    assert repository.list_chunks(document.id) == []


def test_parser_pool_busy_fails_fast(monkeypatch, tmp_path) -> None:
    from threading import BoundedSemaphore

    from ragforge.services import documents as documents_module

    repository = InMemoryRepository()
    settings, _storage, service = _uploaded_service(tmp_path)
    document, _ = service.upload(
        repository, data=b"Parser pool busy ingestion content.", filename="busy-parser.txt"
    )
    queued = service.mark_queued(repository, document.id)
    locked_pool = BoundedSemaphore(1)
    assert locked_pool.acquire(blocking=False)
    monkeypatch.setattr(documents_module, "_PARSER_SLOTS", locked_pool)

    result = service.ingest(repository, document.id, claim_token=queued.ingest_claim_token)
    assert result is not None
    assert result.status == "failed"
    assert result.error_message == "Document parser is busy; retry later"
    assert result.ingest_claim_token is None
    assert repository.list_chunks(document.id) == []


def test_ingestion_task_queue_busy_marks_claim_failed(tmp_path) -> None:
    from threading import BoundedSemaphore

    from ragforge.embeddings.factory import build_embedding_provider

    repository = InMemoryRepository()
    settings, storage, service = _uploaded_service(tmp_path)
    document, _ = service.upload(
        repository, data=b"Queue busy ingestion content.", filename="busy.txt"
    )
    queued = service.mark_queued(repository, document.id)
    slots = BoundedSemaphore(1)
    assert slots.acquire(blocking=False)

    tasks.run_ingestion_task(
        repo_provider=MemoryRepositoryProvider(repository),
        settings=settings,
        embedding_provider=build_embedding_provider(settings),
        storage=storage,
        document_id=document.id,
        claim_token=queued.ingest_claim_token,
        slots=slots,
        queue_timeout_seconds=0,
    )
    stored = repository.get_document(document.id)
    assert stored is not None
    assert stored.status == "failed"
    assert stored.error_message == "Ingestion queue is busy; please retry"
    assert stored.ingest_claim_token is None


def test_async_ingestion_waiter_exits_when_claim_is_superseded(tmp_path) -> None:
    import asyncio
    import time
    from threading import BoundedSemaphore

    from ragforge.embeddings.factory import build_embedding_provider

    repository = InMemoryRepository()
    settings, storage, service = _uploaded_service(tmp_path)
    document, _ = service.upload(
        repository, data=b"Superseded waiter ingestion content.", filename="waiter.txt"
    )
    queued = service.mark_queued(repository, document.id)
    old_token = queued.ingest_claim_token
    assert old_token is not None
    # A newer requeue rotates the claim token while the first waiter holds a
    # superseded token; the blocked first waiter must exit without a slot.
    requeued = service.mark_queued(repository, document.id)
    assert requeued.ingest_claim_token not in (None, old_token)
    slots = BoundedSemaphore(1)
    assert slots.acquire(blocking=False)

    started = time.monotonic()
    asyncio.run(
        tasks.run_ingestion_task_async(
            repo_provider=MemoryRepositoryProvider(repository),
            settings=settings,
            embedding_provider=build_embedding_provider(settings),
            storage=storage,
            document_id=document.id,
            claim_token=old_token,
            slots=slots,
            queue_timeout_seconds=5,
        )
    )
    elapsed = time.monotonic() - started
    assert elapsed < 1.5
    stored = repository.get_document(document.id)
    assert stored is not None
    assert stored.status == "queued"
    assert stored.ingest_claim_token == requeued.ingest_claim_token
    assert stored.error_message is None
    # The waiting task did not steal or corrupt the occupied slot.
    assert slots.acquire(blocking=False) is False
    slots.release()


def test_async_ingestion_waiter_with_current_claim_times_out_safely(tmp_path) -> None:
    import asyncio
    from threading import BoundedSemaphore

    from ragforge.embeddings.factory import build_embedding_provider

    repository = InMemoryRepository()
    settings, storage, service = _uploaded_service(tmp_path)
    document, _ = service.upload(
        repository, data=b"Current claim waiter timeout content.", filename="waiter-timeout.txt"
    )
    queued = service.mark_queued(repository, document.id)
    slots = BoundedSemaphore(1)
    assert slots.acquire(blocking=False)

    asyncio.run(
        tasks.run_ingestion_task_async(
            repo_provider=MemoryRepositoryProvider(repository),
            settings=settings,
            embedding_provider=build_embedding_provider(settings),
            storage=storage,
            document_id=document.id,
            claim_token=queued.ingest_claim_token,
            slots=slots,
            queue_timeout_seconds=0.05,
        )
    )
    stored = repository.get_document(document.id)
    assert stored is not None
    assert stored.status == "failed"
    assert stored.error_message == "Ingestion queue is busy; please retry"
    assert stored.ingest_claim_token is None
    slots.release()


def test_evaluation_task_queue_busy_marks_run_failed() -> None:
    from threading import BoundedSemaphore

    repository = InMemoryRepository()
    run_id = uuid.uuid4()
    repository.add_evaluation_run(
        EvaluationRunRecord(
            id=run_id,
            status="running",
            dataset_name="sample",
            dataset_version="1.0.0",
            config={"evaluation_type": "retrieval"},
            created_at=datetime.now(tz=UTC),
        )
    )

    class NeverRunService:
        settings = make_settings()

        def execute_run(self, *_args, **_kwargs) -> None:
            raise AssertionError("execute_run must not be called without a slot")

    slots = BoundedSemaphore(1)
    assert slots.acquire(blocking=False)
    tasks.run_evaluation_task(
        repo_provider=MemoryRepositoryProvider(repository),
        service=NeverRunService(),  # type: ignore[arg-type]
        run_id=run_id,
        plan=None,  # type: ignore[arg-type]
        slots=slots,
        queue_timeout_seconds=0,
    )
    stored = repository.get_evaluation_run(run_id)
    assert stored is not None
    assert stored.status == "failed"
    assert stored.error_message == "Evaluation queue is busy; please retry"


def test_evaluation_task_records_safe_failure_for_uncaught_error() -> None:
    repository = InMemoryRepository()
    run_id = uuid.uuid4()
    repository.add_evaluation_run(
        EvaluationRunRecord(
            id=run_id,
            status="running",
            dataset_name="sample",
            dataset_version="1.0.0",
            config={"evaluation_type": "retrieval"},
            created_at=datetime.now(tz=UTC),
        )
    )
    provider = MemoryRepositoryProvider(repository)

    class CrashingService:
        def execute_run(self, repo, run_id, plan):
            raise RuntimeError("unexpected crash with secret sk-abcdefghijklmnop")

    tasks.run_evaluation_task(
        repo_provider=provider,
        service=CrashingService(),  # type: ignore[arg-type]
        run_id=run_id,
        plan=None,  # type: ignore[arg-type]
    )
    stored = repository.get_evaluation_run(run_id)
    assert stored is not None
    assert stored.status == "failed"
    assert stored.results is None
    assert stored.report_markdown is None
    assert stored.error_message == "Evaluation failed due to an internal error"
    assert stored.completed_at is not None
    assert "sk-abcdefghijklmnop" not in (stored.error_message or "")
