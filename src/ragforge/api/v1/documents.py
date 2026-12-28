"""Document upload, ingestion, status, listing, and deletion routes."""

from __future__ import annotations

import threading
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, File, Query, Request, Response, UploadFile
from fastapi import status as http_status
from starlette.concurrency import run_in_threadpool

from ragforge.api.deps import get_repo_provider, get_repository
from ragforge.api.schemas.documents import (
    DocumentListResponse,
    DocumentResponse,
    DocumentStatusResponse,
    UploadResponse,
)
from ragforge.core.config import Settings
from ragforge.core.errors import PayloadTooLargeError, RateLimitError
from ragforge.db.provider import RepositoryProvider
from ragforge.db.repository import Repository
from ragforge.services.documents import DocumentService
from ragforge.services.tasks import run_ingestion_task_async

router = APIRouter(prefix="/documents", tags=["documents"])

# Serializes the pending-ingestion count and queueing for this API process.
# Like the other request/job guards this is in-process (per-process bound).
_INGESTION_SUBMIT_LOCK = threading.Lock()


def get_document_service(request: Request) -> DocumentService:
    return DocumentService(
        settings=request.app.state.settings,
        embedding_provider=request.app.state.embedding_provider,
        storage=request.app.state.storage,
    )


async def _read_limited_upload(file: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    try:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise PayloadTooLargeError("Uploaded file exceeds the size limit")
            chunks.append(chunk)
    finally:
        await file.close()
    return b"".join(chunks)


@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=http_status.HTTP_201_CREATED,
    summary="Upload and register a document",
)
async def upload_document(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    provider: RepositoryProvider = Depends(get_repo_provider),
    service: DocumentService = Depends(get_document_service),
) -> UploadResponse:
    settings: Settings = request.app.state.settings
    filename = file.filename
    data = await _read_limited_upload(file, settings.max_upload_bytes)

    def _register() -> tuple[object, bool]:
        with provider.session() as repo:
            return service.upload(repo, data=data, filename=filename)

    # Validation, hashing, storage, and DB work are synchronous; keep them off
    # the event loop.
    document, duplicate = await run_in_threadpool(_register)
    if duplicate:
        response.status_code = http_status.HTTP_200_OK
    return UploadResponse(
        document=DocumentResponse.model_validate(document),
        duplicate=duplicate,
    )


@router.post(
    "/{document_id}/ingest",
    response_model=DocumentResponse,
    status_code=http_status.HTTP_202_ACCEPTED,
    summary="Queue ingestion for an uploaded document",
)
def ingest_document(
    document_id: UUID,
    request: Request,
    background_tasks: BackgroundTasks,
    provider: RepositoryProvider = Depends(get_repo_provider),
    service: DocumentService = Depends(get_document_service),
) -> DocumentResponse:
    settings: Settings = request.app.state.settings
    with _INGESTION_SUBMIT_LOCK, provider.session() as repo:
        pending = repo.count_documents_by_status(
            ("queued", "processing"), exclude_document_id=document_id
        )
        if pending >= settings.ingestion_max_pending:
            raise RateLimitError("Too many ingestion tasks are already pending; retry later")
        document = service.mark_queued(repo, document_id)
    background_tasks.add_task(
        run_ingestion_task_async,
        repo_provider=provider,
        settings=settings,
        embedding_provider=request.app.state.embedding_provider,
        storage=request.app.state.storage,
        document_id=document_id,
        claim_token=document.ingest_claim_token,
        slots=request.app.state.ingestion_slots,
    )
    return DocumentResponse.model_validate(document)


@router.get(
    "/{document_id}/status",
    response_model=DocumentStatusResponse,
    summary="Inspect document processing status",
)
def get_document_status(
    document_id: UUID,
    service: DocumentService = Depends(get_document_service),
    repo: Repository = Depends(get_repository),
) -> DocumentStatusResponse:
    document, chunk_count = service.get_status(repo, document_id)
    return DocumentStatusResponse(
        document_id=document.id,
        status=document.status,
        error_message=document.error_message,
        chunk_count=chunk_count,
        embedding_model=document.embedding_model,
        embedding_dimension=document.embedding_dimension,
        parser_version=document.parser_version,
        updated_at=document.updated_at,
        ingested_at=document.ingested_at,
    )


@router.get("", response_model=DocumentListResponse, summary="List documents")
def list_documents(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    service: DocumentService = Depends(get_document_service),
    repo: Repository = Depends(get_repository),
) -> DocumentListResponse:
    items, total = service.list_documents(repo, limit=limit, offset=offset)
    return DocumentListResponse(
        items=[DocumentResponse.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.delete(
    "/{document_id}",
    status_code=http_status.HTTP_204_NO_CONTENT,
    summary="Delete a document, its chunks, and vectors",
)
def delete_document(
    document_id: UUID,
    provider: RepositoryProvider = Depends(get_repo_provider),
    service: DocumentService = Depends(get_document_service),
) -> Response:
    with provider.session() as repo:
        storage_key = service.delete_document(repo, document_id)
    # The DB delete has committed; blob cleanup is best-effort so an unlink
    # failure cannot roll back or hide the authoritative DB deletion.
    service.delete_stored_file(storage_key)
    return Response(status_code=http_status.HTTP_204_NO_CONTENT)
