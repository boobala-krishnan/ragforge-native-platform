"""Background task entry points, queue slots, and startup stale-task reaping."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from threading import BoundedSemaphore
from typing import TYPE_CHECKING

from starlette.concurrency import run_in_threadpool

from ragforge.core.config import Settings
from ragforge.core.storage import LocalStorage
from ragforge.db.provider import RepositoryProvider
from ragforge.embeddings.base import EmbeddingProvider
from ragforge.services.documents import DocumentService

if TYPE_CHECKING:
    from ragforge.evaluation.service import EvaluationPlan, EvaluationService

logger = logging.getLogger(__name__)

_SAFE_INGESTION_ERROR = "Ingestion failed due to an internal error"
_SAFE_EVALUATION_ERROR = "Evaluation failed due to an internal error"
_SAFE_INGESTION_BUSY_ERROR = "Ingestion queue is busy; please retry"
_SAFE_EVALUATION_BUSY_ERROR = "Evaluation queue is busy; please retry"
REAPER_ERROR_MESSAGE = "Interrupted by server restart; re-queue or retry"


def _record_ingestion_failure(
    repo_provider: RepositoryProvider,
    document_id: uuid.UUID,
    *,
    claim_token: str | None = None,
    error_message: str = _SAFE_INGESTION_ERROR,
) -> None:
    """Best-effort failure status update when a task fails outside ingest()."""
    try:
        with repo_provider.session() as repo:
            if claim_token is not None:
                for expected_status in ("processing", "queued"):
                    updated = repo.update_document_if_claim(
                        document_id,
                        claim_token=claim_token,
                        expected_status=expected_status,
                        status="failed",
                        error_message=error_message,
                        ingest_claim_token=None,
                    )
                    if updated is not None:
                        return
                return
            for expected_status in ("queued", "processing"):
                updated = repo.update_document_if_status(
                    document_id,
                    expected_status=expected_status,
                    status="failed",
                    error_message=error_message,
                    ingest_claim_token=None,
                )
                if updated is not None:
                    return
    except Exception as recovery_exc:  # noqa: BLE001 - never crash background task
        logger.error(
            "Could not record ingestion failure for document %s (%s)",
            document_id,
            type(recovery_exc).__name__,
        )


def _execute_ingestion_job(
    *,
    repo_provider: RepositoryProvider,
    settings: Settings,
    embedding_provider: EmbeddingProvider,
    storage: LocalStorage,
    document_id: uuid.UUID,
    claim_token: str | None,
) -> None:
    service = DocumentService(
        settings=settings, embedding_provider=embedding_provider, storage=storage
    )
    try:
        with repo_provider.session() as repo:
            service.ingest(repo, document_id, claim_token=claim_token)
    except Exception as exc:  # noqa: BLE001 - background task must not crash server
        logger.error(
            "Background ingestion task failed for document %s (%s)",
            document_id,
            type(exc).__name__,
        )
        _record_ingestion_failure(repo_provider, document_id, claim_token=claim_token)


def _ingestion_claim_is_current(
    repo_provider: RepositoryProvider,
    document_id: uuid.UUID,
    claim_token: str,
) -> bool:
    """Return False when a queued task's claim token is no longer current.

    Repeatedly re-queuing a pending document rotates its claim token; waiting
    tasks holding superseded tokens can exit early instead of piling up as
    idle waiters. If the lookup itself fails, fail open (return True) so the
    normal atomic claim path decides and a transient DB error never drops work.
    """
    try:
        with repo_provider.session() as repo:
            document = repo.get_document(document_id)
    except Exception as exc:  # noqa: BLE001 - fail open on lookup errors
        logger.warning(
            "Could not check claim token for waiting document %s (%s)",
            document_id,
            type(exc).__name__,
        )
        return True
    return (
        document is not None
        and document.ingest_claim_token == claim_token
        and document.status in ("queued", "processing")
    )


async def _acquire_slot_async(
    slots: BoundedSemaphore,
    timeout: float,
    *,
    keep_waiting: Callable[[], Awaitable[bool]] | None = None,
) -> str:
    """Wait for a job slot without occupying a shared threadpool worker.

    Returns ``"acquired"``, ``"timeout"``, or ``"stale"`` (when ``keep_waiting``
    reports the queued work was superseded). The semaphore is thread-safe;
    polling non-blocking acquires (at most every 20 ms) keeps both the event
    loop and Starlette's shared threadpool free while a background task waits
    in the bounded queue. ``keep_waiting`` is checked immediately and then at
    most every 250 ms so claim-token lookups stay bounded.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + max(0.0, timeout)
    next_claim_check = loop.time()
    while True:
        if keep_waiting is not None and loop.time() >= next_claim_check:
            if not await keep_waiting():
                return "stale"
            next_claim_check = loop.time() + 0.25
        if slots.acquire(blocking=False):
            return "acquired"
        remaining = deadline - loop.time()
        if remaining <= 0:
            return "timeout"
        await asyncio.sleep(min(0.02, remaining))


def run_ingestion_task(
    *,
    repo_provider: RepositoryProvider,
    settings: Settings,
    embedding_provider: EmbeddingProvider,
    storage: LocalStorage,
    document_id: uuid.UUID,
    claim_token: str | None = None,
    slots: BoundedSemaphore | None = None,
    queue_timeout_seconds: float | None = None,
) -> None:
    """Synchronous ingestion entry point for direct/unit use.

    API routes use ``run_ingestion_task_async`` so waiting on ``slots`` does not
    block Starlette's shared request threadpool.
    """
    if slots is not None:
        timeout = (
            settings.background_queue_timeout_seconds
            if queue_timeout_seconds is None
            else queue_timeout_seconds
        )
        if not slots.acquire(timeout=timeout):
            logger.warning("Ingestion queue is full; failing document %s safely", document_id)
            _record_ingestion_failure(
                repo_provider,
                document_id,
                claim_token=claim_token,
                error_message=_SAFE_INGESTION_BUSY_ERROR,
            )
            return
    try:
        _execute_ingestion_job(
            repo_provider=repo_provider,
            settings=settings,
            embedding_provider=embedding_provider,
            storage=storage,
            document_id=document_id,
            claim_token=claim_token,
        )
    finally:
        if slots is not None:
            slots.release()


async def run_ingestion_task_async(
    *,
    repo_provider: RepositoryProvider,
    settings: Settings,
    embedding_provider: EmbeddingProvider,
    storage: LocalStorage,
    document_id: uuid.UUID,
    claim_token: str | None = None,
    slots: BoundedSemaphore | None = None,
    queue_timeout_seconds: float | None = None,
) -> None:
    """Async background entry point used by API routes.

    The slot wait is asynchronous and only the active ingestion runs on the
    shared threadpool; the pending-admission cap is enforced at submission. A
    waiting task whose claim token was superseded by a newer requeue exits
    early without consuming a slot or touching the document, which bounds
    waiter accumulation from repeated re-queues of the same document.
    """
    if slots is not None:
        timeout = (
            settings.background_queue_timeout_seconds
            if queue_timeout_seconds is None
            else queue_timeout_seconds
        )
        claim_check: Callable[[], Awaitable[bool]] | None = None
        if claim_token is not None:

            async def claim_check() -> bool:
                return await run_in_threadpool(
                    _ingestion_claim_is_current, repo_provider, document_id, claim_token
                )

        outcome = await _acquire_slot_async(slots, timeout, keep_waiting=claim_check)
        if outcome == "stale":
            logger.info("Dropping superseded waiting ingestion task for document %s", document_id)
            return
        if outcome == "timeout":
            logger.warning("Ingestion queue is full; failing document %s safely", document_id)
            await run_in_threadpool(
                _record_ingestion_failure,
                repo_provider,
                document_id,
                claim_token=claim_token,
                error_message=_SAFE_INGESTION_BUSY_ERROR,
            )
            return
    try:
        await run_in_threadpool(
            _execute_ingestion_job,
            repo_provider=repo_provider,
            settings=settings,
            embedding_provider=embedding_provider,
            storage=storage,
            document_id=document_id,
            claim_token=claim_token,
        )
    finally:
        if slots is not None:
            slots.release()


def _record_evaluation_failure(
    repo_provider: RepositoryProvider,
    run_id: uuid.UUID,
    *,
    error_message: str = _SAFE_EVALUATION_ERROR,
) -> None:
    """Best-effort failure status update when execute_run could not persist one."""
    try:
        with repo_provider.session() as repo:
            current = repo.get_evaluation_run(run_id)
            if current is not None and current.status == "running":
                repo.update_evaluation_run(
                    run_id,
                    status="failed",
                    results=None,
                    report_markdown=None,
                    error_message=error_message,
                    completed_at=datetime.now(tz=UTC),
                )
    except Exception as recovery_exc:  # noqa: BLE001 - never crash background task
        logger.error(
            "Could not record evaluation failure for run %s (%s)",
            run_id,
            type(recovery_exc).__name__,
        )


def _execute_evaluation_job(
    *,
    repo_provider: RepositoryProvider,
    service: EvaluationService,
    run_id: uuid.UUID,
    plan: EvaluationPlan,
) -> None:
    try:
        with repo_provider.session() as repo:
            service.execute_run(repo, run_id, plan)
    except Exception as exc:  # noqa: BLE001 - background task must not crash server
        logger.error(
            "Background evaluation task failed for run %s (%s)",
            run_id,
            type(exc).__name__,
        )
        _record_evaluation_failure(repo_provider, run_id)


def run_evaluation_task(
    *,
    repo_provider: RepositoryProvider,
    service: EvaluationService,
    run_id: uuid.UUID,
    plan: EvaluationPlan,
    slots: BoundedSemaphore | None = None,
    queue_timeout_seconds: float | None = None,
) -> None:
    """Synchronous evaluation entry point for direct/unit use."""
    if slots is not None:
        timeout = (
            service.settings.background_queue_timeout_seconds
            if queue_timeout_seconds is None
            else queue_timeout_seconds
        )
        if not slots.acquire(timeout=timeout):
            logger.warning("Evaluation queue is full; failing run %s safely", run_id)
            _record_evaluation_failure(
                repo_provider, run_id, error_message=_SAFE_EVALUATION_BUSY_ERROR
            )
            return
    try:
        _execute_evaluation_job(
            repo_provider=repo_provider,
            service=service,
            run_id=run_id,
            plan=plan,
        )
    finally:
        if slots is not None:
            slots.release()


async def run_evaluation_task_async(
    *,
    repo_provider: RepositoryProvider,
    service: EvaluationService,
    run_id: uuid.UUID,
    plan: EvaluationPlan,
    slots: BoundedSemaphore | None = None,
    queue_timeout_seconds: float | None = None,
) -> None:
    """Async evaluation background entry point used by API routes."""
    if slots is not None:
        timeout = (
            service.settings.background_queue_timeout_seconds
            if queue_timeout_seconds is None
            else queue_timeout_seconds
        )
        if await _acquire_slot_async(slots, timeout) != "acquired":
            logger.warning("Evaluation queue is full; failing run %s safely", run_id)
            await run_in_threadpool(
                _record_evaluation_failure,
                repo_provider,
                run_id,
                error_message=_SAFE_EVALUATION_BUSY_ERROR,
            )
            return
    try:
        await run_in_threadpool(
            _execute_evaluation_job,
            repo_provider=repo_provider,
            service=service,
            run_id=run_id,
            plan=plan,
        )
    finally:
        if slots is not None:
            slots.release()


def reap_orphaned_tasks(repo_provider: RepositoryProvider) -> dict[str, int]:
    """Fail documents/evaluations left in non-terminal states by a dead process.

    In-process BackgroundTasks do not survive a restart; this startup pass makes
    stale rows terminal and actionable instead of leaving them queued/running.
    """
    with repo_provider.session() as repo:
        documents = repo.mark_stale_documents_failed(error_message=REAPER_ERROR_MESSAGE)
        evaluations = repo.mark_stale_evaluations_failed(error_message=REAPER_ERROR_MESSAGE)
    return {"documents": documents, "evaluations": evaluations}
