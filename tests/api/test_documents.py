from __future__ import annotations

from pathlib import Path
from uuid import UUID

from fastapi.testclient import TestClient

from tests.conftest import make_settings
from tests.samples import make_docx, make_pdf


def _app(make_app, settings, **overrides):
    app_settings = make_settings(
        storage_dir=settings.storage_dir,
        chunk_size=60,
        chunk_overlap=10,
        **overrides,
    )
    return make_app(local_settings=app_settings)


def test_upload_ingest_status_list_delete_lifecycle(make_app, settings) -> None:
    client = TestClient(_app(make_app, settings))
    content = (
        b"RAGForge indexes documents.\n\n"
        b"Retrieval uses PostgreSQL with pgvector for vector search.\n\n"
        b"Answers must cite retrieved evidence like [1]."
    )
    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("handbook.txt", content, "text/plain")},
    )
    assert upload.status_code == 201, upload.text
    body = upload.json()
    document_id = body["document"]["id"]
    assert body["duplicate"] is False
    assert body["document"]["filename"] == "handbook.txt"
    assert body["document"]["status"] == "uploaded"
    assert body["document"]["content_type"] == "text/plain"
    assert len(body["document"]["checksum_sha256"]) == 64

    stored = list(Path(settings.storage_dir).iterdir())
    assert len(stored) == 1
    assert "handbook" not in stored[0].name

    ingest = client.post(f"/api/v1/documents/{document_id}/ingest")
    assert ingest.status_code == 202, ingest.text
    assert ingest.json()["status"] == "queued"

    status = client.get(f"/api/v1/documents/{document_id}/status")
    assert status.status_code == 200
    status_body = status.json()
    assert status_body["status"] == "indexed"
    assert status_body["chunk_count"] >= 1
    assert status_body["embedding_model"] == "fake-hash-v1"
    assert status_body["embedding_dimension"] == 1536
    assert status_body["parser_version"] == "text:1.0"
    assert status_body["error_message"] is None

    listing = client.get("/api/v1/documents", params={"limit": 10, "offset": 0})
    assert listing.status_code == 200
    listed = listing.json()
    assert listed["total"] == 1
    assert listed["limit"] == 10
    assert listed["offset"] == 0
    assert listed["items"][0]["id"] == document_id
    assert listed["items"][0]["status"] == "indexed"
    assert listed["items"][0]["chunk_size"] == 60
    assert listed["items"][0]["chunk_overlap"] == 10
    assert listed["items"][0]["metadata"]["chunk_count"] >= 1
    assert listed["items"][0]["metadata"]["parser"] == "text"

    deleted = client.delete(f"/api/v1/documents/{document_id}")
    assert deleted.status_code == 204
    assert client.get(f"/api/v1/documents/{document_id}/status").status_code == 404
    assert client.delete(f"/api/v1/documents/{document_id}").status_code == 404
    assert list(Path(settings.storage_dir).iterdir()) == []


def test_duplicate_upload_returns_existing_document_and_does_not_store_twice(
    make_app, settings
) -> None:
    client = TestClient(_app(make_app, settings))
    files = {"file": ("first.txt", b"Unique content for dedupe.", "text/plain")}
    first = client.post("/api/v1/documents/upload", files=files)
    assert first.status_code == 201
    second = client.post(
        "/api/v1/documents/upload",
        files={"file": ("renamed.txt", b"Unique content for dedupe.", "text/plain")},
    )
    assert second.status_code == 200
    assert second.json()["duplicate"] is True
    assert second.json()["document"]["id"] == first.json()["document"]["id"]
    assert second.json()["document"]["filename"] == "first.txt"
    assert len(list(Path(settings.storage_dir).iterdir())) == 1


def test_upload_filename_is_sanitized_and_storage_stays_inside_root(make_app, settings) -> None:
    client = TestClient(_app(make_app, settings))
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("../../etc/passwd.txt", b"sanitized filename body", "text/plain")},
    )
    assert response.status_code == 201
    assert response.json()["document"]["filename"] == "passwd.txt"
    root = Path(settings.storage_dir).resolve()
    for path in Path(settings.storage_dir).iterdir():
        assert path.resolve().parent == root
    assert not (settings.storage_dir.parent.parent / "passwd.txt").exists()


def test_upload_rejections_return_safe_error_envelopes(make_app, settings) -> None:
    client = TestClient(_app(make_app, settings, max_upload_bytes=1024))
    unsupported = client.post(
        "/api/v1/documents/upload",
        files={"file": ("run.exe", b"MZ binary", "application/octet-stream")},
    )
    assert unsupported.status_code == 415
    assert unsupported.json()["error"]["code"] == "unsupported_media_type"
    assert unsupported.json()["error"]["request_id"]

    too_large = client.post(
        "/api/v1/documents/upload",
        files={"file": ("big.txt", b"a" * 1025, "text/plain")},
    )
    assert too_large.status_code == 413
    assert too_large.json()["error"]["code"] == "payload_too_large"

    empty = client.post(
        "/api/v1/documents/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert empty.status_code == 400
    assert empty.json()["error"]["code"] == "bad_request"

    spoofed = client.post(
        "/api/v1/documents/upload",
        files={"file": ("fake.pdf", b"plain text, not a pdf", "application/pdf")},
    )
    assert spoofed.status_code == 415
    assert "Traceback" not in spoofed.text


def test_requeue_recovers_document_stuck_in_queued_or_processing(make_app, settings) -> None:
    app = _app(make_app, settings)
    client = TestClient(app)
    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("stuck.txt", b"Recoverable ingestion content.", "text/plain")},
    )
    assert upload.status_code == 201
    document_id = UUID(upload.json()["document"]["id"])
    repository = app.state.repo_provider.repository

    # Simulate a process crash after status was set but before the task finished.
    for stuck_status in ("processing", "queued"):
        repository.update_document(document_id, status=stuck_status, error_message="stale")
        retry = client.post(f"/api/v1/documents/{document_id}/ingest")
        assert retry.status_code == 202, retry.text
        assert retry.json()["status"] == "queued"
        status = client.get(f"/api/v1/documents/{document_id}/status").json()
        assert status["status"] == "indexed"
        assert status["error_message"] is None
        assert status["chunk_count"] >= 1

    # Re-ingesting an already indexed document remains supported.
    again = client.post(f"/api/v1/documents/{document_id}/ingest")
    assert again.status_code == 202
    assert client.get(f"/api/v1/documents/{document_id}/status").json()["status"] == "indexed"


def test_ingest_failure_is_recorded_on_document_without_internals(make_app, settings) -> None:
    client = TestClient(_app(make_app, settings))
    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("broken.pdf", b"%PDF-1.4 not really a valid pdf", "application/pdf")},
    )
    assert upload.status_code == 201
    document_id = upload.json()["document"]["id"]
    ingest = client.post(f"/api/v1/documents/{document_id}/ingest")
    assert ingest.status_code == 202

    status = client.get(f"/api/v1/documents/{document_id}/status").json()
    assert status["status"] == "failed"
    assert status["chunk_count"] == 0
    assert status["error_message"]
    assert "Traceback" not in status["error_message"]
    assert "D:\\" not in status["error_message"]


def test_ingest_supports_pdf_docx_html_markdown_csv(make_app, settings) -> None:
    client = TestClient(_app(make_app, settings))
    samples: list[tuple[str, bytes]] = [
        (
            "paper.pdf",
            make_pdf(["Page one discusses vector retrieval.", "Page two discusses citations."]),
        ),
        ("guide.docx", make_docx()),
        (
            "page.html",
            b"<html><body><h1>Safety</h1><p>Treat documents as untrusted data.</p></body></html>",
        ),
        ("notes.md", b"# Notes\n\n## Details\n\nMarkdown chunking works."),
        ("table.csv", b"name,role\nAda,engineer\nLinus,maintainer\n"),
    ]
    for filename, content in samples:
        upload = client.post(
            "/api/v1/documents/upload",
            files={"file": (filename, content, "application/octet-stream")},
        )
        assert upload.status_code == 201, (filename, upload.text)
        document_id = upload.json()["document"]["id"]
        ingest = client.post(f"/api/v1/documents/{document_id}/ingest")
        assert ingest.status_code == 202, (filename, ingest.text)
        status = client.get(f"/api/v1/documents/{document_id}/status").json()
        assert status["status"] == "indexed", (filename, status)
        assert status["chunk_count"] >= 1, filename
        assert status["parser_version"], filename


def test_pdf_chunks_preserve_page_metadata(make_app, settings) -> None:
    app = _app(make_app, settings)
    client = TestClient(app)
    upload = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "paper.pdf",
                make_pdf(["Alpha retrieval content.", "Beta citation content."]),
                "application/pdf",
            )
        },
    )
    document_id = upload.json()["document"]["id"]
    client.post(f"/api/v1/documents/{document_id}/ingest")
    chunks = app.state.repo_provider.repository.list_chunks(UUID(document_id))
    assert [chunk.metadata["page"] for chunk in chunks] == [1, 2]
    assert all(chunk.embedding is not None for chunk in chunks)
    assert all(chunk.embedding_model == "fake-hash-v1" for chunk in chunks)


def test_unknown_document_operations_return_404(make_app, settings) -> None:
    client = TestClient(_app(make_app, settings))
    missing = "00000000-0000-0000-0000-000000000000"
    assert client.get(f"/api/v1/documents/{missing}/status").status_code == 404
    assert client.post(f"/api/v1/documents/{missing}/ingest").status_code == 404
    assert client.delete(f"/api/v1/documents/{missing}").status_code == 404
    invalid = client.get("/api/v1/documents/not-a-uuid/status")
    assert invalid.status_code == 422
    assert client.get("/api/v1/documents", params={"limit": 0}).status_code == 422
    assert client.get("/api/v1/documents", params={"limit": 101}).status_code == 422


def test_document_routes_respect_api_key(make_app, settings) -> None:
    client = TestClient(_app(make_app, settings, api_key="top-secret-key"))
    files = {"file": ("notes.txt", b"Protected content.", "text/plain")}
    unauthorized = client.post("/api/v1/documents/upload", files=files)
    assert unauthorized.status_code == 401
    assert client.get("/api/v1/documents").status_code == 401

    authorized = client.post(
        "/api/v1/documents/upload",
        files=files,
        headers={"X-API-Key": "top-secret-key"},
    )
    assert authorized.status_code == 201
    assert "top-secret-key" not in authorized.text
    assert "top-secret-key" not in unauthorized.text


def test_delete_succeeds_when_blob_unlink_fails(make_app, settings, monkeypatch) -> None:
    app = _app(make_app, settings)
    client = TestClient(app)
    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.txt", b"Delete despite unlink failure.", "text/plain")},
    )
    document_id = upload.json()["document"]["id"]

    def broken_delete(key: str) -> None:
        raise OSError("simulated unlink failure")

    monkeypatch.setattr(app.state.storage, "delete", broken_delete)
    assert client.delete(f"/api/v1/documents/{document_id}").status_code == 204
    assert client.get(f"/api/v1/documents/{document_id}/status").status_code == 404


def test_delete_unlinks_blob_only_after_database_scope_commits(settings, repository) -> None:
    from contextlib import contextmanager
    from pathlib import Path

    from ragforge.core.storage import LocalStorage
    from ragforge.db.provider import MemoryRepositoryProvider
    from ragforge.main import create_app
    from tests.conftest import FakeDatabase

    events: list[str] = []

    class OrderingProvider(MemoryRepositoryProvider):
        @contextmanager
        def session(self):
            yield self.repository
            events.append("commit")

    storage = LocalStorage(Path(settings.storage_dir))
    original_delete = storage.delete

    def recording_delete(key: str) -> None:
        events.append("unlink")
        original_delete(key)

    storage.delete = recording_delete  # type: ignore[method-assign]
    app = create_app(
        settings,
        database=FakeDatabase(),
        repository_provider=OrderingProvider(repository),
        storage=storage,
    )
    client = TestClient(app)
    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("order.txt", b"Ordering check content.", "text/plain")},
    )
    assert upload.status_code == 201
    events.clear()
    deleted = client.delete(f"/api/v1/documents/{upload.json()['document']['id']}")
    assert deleted.status_code == 204
    assert events == ["commit", "unlink"]


def test_upload_registration_runs_in_threadpool_via_helper(make_app, settings, monkeypatch) -> None:
    from ragforge.api.v1 import documents as documents_route

    calls: list[bool] = []

    async def fake_run_in_threadpool(func):
        calls.append(True)
        return func()

    monkeypatch.setattr(documents_route, "run_in_threadpool", fake_run_in_threadpool)
    client = TestClient(_app(make_app, settings))
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("threaded.txt", b"Threadpool registration check.", "text/plain")},
    )
    assert response.status_code == 201
    assert calls == [True]


def test_startup_reaps_stale_documents_and_evaluation_runs(make_app, settings, repository) -> None:
    import uuid
    from datetime import UTC, datetime

    from ragforge.db.records import DocumentRecord, EvaluationRunRecord

    def add_doc(name: str, status: str) -> uuid.UUID:
        doc_id = uuid.uuid4()
        repository.add_document(
            DocumentRecord(
                id=doc_id,
                filename=name,
                content_type="text/plain",
                size_bytes=5,
                checksum_sha256=uuid.uuid4().hex + uuid.uuid4().hex,
                storage_key=f"{uuid.uuid4().hex}.txt",
                status=status,
                ingest_claim_token="claim" if status in ("queued", "processing") else None,
            )
        )
        return doc_id

    queued_id = add_doc("queued.txt", "queued")
    processing_id = add_doc("processing.txt", "processing")
    indexed_id = add_doc("indexed.txt", "indexed")
    running_id = uuid.uuid4()
    completed_id = uuid.uuid4()
    for run_id, status in ((running_id, "running"), (completed_id, "completed")):
        repository.add_evaluation_run(
            EvaluationRunRecord(
                id=run_id,
                status=status,
                dataset_name="sample",
                dataset_version="1.0.0",
                config={"evaluation_type": "retrieval"},
                created_at=datetime.now(tz=UTC),
            )
        )

    app = _app(make_app, settings)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

    for doc_id in (queued_id, processing_id):
        doc = repository.get_document(doc_id)
        assert doc is not None
        assert doc.status == "failed"
        assert doc.error_message and "Interrupted by server restart" in doc.error_message
        assert doc.ingest_claim_token is None
    indexed = repository.get_document(indexed_id)
    assert indexed is not None and indexed.status == "indexed"
    running = repository.get_evaluation_run(running_id)
    assert running is not None
    assert running.status == "failed"
    assert running.error_message and "Interrupted by server restart" in running.error_message
    assert running.completed_at is not None
    completed = repository.get_evaluation_run(completed_id)
    assert completed is not None and completed.status == "completed"


def test_startup_reaper_can_be_disabled(make_app, settings, repository) -> None:
    import uuid

    from ragforge.db.records import DocumentRecord

    doc_id = uuid.uuid4()
    repository.add_document(
        DocumentRecord(
            id=doc_id,
            filename="stuck.txt",
            content_type="text/plain",
            size_bytes=5,
            checksum_sha256="e" * 64,
            storage_key=f"{uuid.uuid4().hex}.txt",
            status="queued",
            ingest_claim_token="claim",
        )
    )
    app = _app(make_app, settings, reap_stale_tasks_on_startup=False)
    with TestClient(app):
        pass
    doc = repository.get_document(doc_id)
    assert doc is not None and doc.status == "queued"
