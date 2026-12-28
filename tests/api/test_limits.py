from __future__ import annotations

import json
import uuid
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI
from fastapi.testclient import TestClient

from ragforge.core.config import Settings
from ragforge.core.rate_limit import ConcurrencyLimiter, TokenBucketRateLimiter
from ragforge.db.records import EvaluationRunRecord
from tests.conftest import make_settings


def _settings(settings: Settings, **overrides) -> Settings:
    values: dict[str, object] = {"storage_dir": settings.storage_dir}
    values.update(overrides)
    return make_settings(**values)


def test_token_bucket_rate_limiter_refills_and_honors_burst() -> None:
    now = [0.0]
    limiter = TokenBucketRateLimiter(per_minute=60, burst=2, clock=lambda: now[0])
    assert limiter.allow("client") == (True, 0.0)
    assert limiter.allow("client") == (True, 0.0)
    allowed, retry_after = limiter.allow("client")
    assert allowed is False
    assert 0.9 <= retry_after <= 1.1
    assert limiter.allow("other-client") == (True, 0.0)
    now[0] = 1.0
    assert limiter.allow("client") == (True, 0.0)


def test_token_bucket_can_be_disabled_and_concurrency_limiter_tracks_active() -> None:
    disabled = TokenBucketRateLimiter(per_minute=0, burst=1)
    assert all(disabled.allow("client") == (True, 0.0) for _ in range(5))
    limiter = ConcurrencyLimiter(2)
    assert limiter.try_acquire() is True
    assert limiter.try_acquire() is True
    assert limiter.try_acquire() is False
    assert limiter.active == 2
    limiter.release()
    assert limiter.active == 1
    assert limiter.try_acquire() is True


def test_request_rate_limit_returns_429_envelope_and_exempts_health(make_app, settings) -> None:
    local = _settings(
        settings,
        request_rate_limit_per_minute=60,
        request_rate_limit_burst=2,
    )
    client = TestClient(make_app(local_settings=local))

    assert client.get("/api/v1/documents").status_code == 200
    assert client.get("/api/v1/documents").status_code == 200
    limited = client.get("/api/v1/documents")
    assert limited.status_code == 429
    assert limited.headers["retry-after"] == "1"
    assert limited.headers["x-request-id"]
    assert limited.headers["x-content-type-options"] == "nosniff"
    error = limited.json()["error"]
    assert error["code"] == "rate_limited"
    assert error["request_id"] == limited.headers["x-request-id"]

    # Health/readiness probes do not consume request tokens.
    for _ in range(5):
        assert client.get("/health").status_code == 200
    assert client.get("/api/v1/documents").status_code == 429


def test_rate_limit_can_be_disabled(make_app, settings) -> None:
    local = _settings(
        settings,
        request_rate_limit_per_minute=0,
        request_rate_limit_burst=1,
    )
    client = TestClient(make_app(local_settings=local))
    for _ in range(5):
        assert client.get("/api/v1/documents").status_code == 200


def test_global_rate_limit_caps_aggregate_traffic(make_app, settings) -> None:
    local = _settings(
        settings,
        request_rate_limit_per_minute=0,
        request_rate_limit_burst=1,
        request_global_rate_limit_per_minute=60,
        request_global_rate_limit_burst=1,
    )
    client = TestClient(make_app(local_settings=local))
    assert client.get("/api/v1/documents").status_code == 200
    limited = client.get("/api/v1/documents")
    assert limited.status_code == 429
    assert limited.headers["retry-after"] == "1"
    assert limited.json()["error"]["code"] == "rate_limited"
    assert client.get("/health").status_code == 200


def test_concurrency_guard_returns_503_and_releases(make_app, settings) -> None:
    app = make_app(local_settings=_settings(settings, max_concurrent_requests=1))
    limiter: ConcurrencyLimiter = app.state.request_concurrency
    assert limiter.try_acquire() is True
    client = TestClient(app)
    try:
        busy = client.get("/api/v1/documents")
        assert busy.status_code == 503
        assert busy.headers["retry-after"] == "1"
        assert busy.json()["error"]["code"] == "service_unavailable"
    finally:
        limiter.release()
    assert client.get("/api/v1/documents").status_code == 200
    assert limiter.active == 0


def test_declared_json_body_limit_rejects_before_parsing(make_app, settings) -> None:
    local = _settings(settings, max_json_body_bytes=1024)
    client = TestClient(make_app(local_settings=local))
    body = json.dumps({"text": "a" * 2048})
    response = client.post(
        "/api/v1/chunking/preview",
        content=body,
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 413
    error = response.json()["error"]
    assert error["code"] == "payload_too_large"
    assert error["request_id"] == response.headers["x-request-id"]
    assert response.headers["x-frame-options"] == "DENY"


def test_streamed_json_body_limit_rejects_without_content_length(make_app, settings) -> None:
    local = _settings(settings, max_json_body_bytes=1024)
    client = TestClient(make_app(local_settings=local))

    def chunks():
        yield b'{"text": "'
        yield b"a" * 2048
        yield b'"}'

    response = client.post(
        "/api/v1/chunking/preview",
        content=chunks(),
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


def test_multipart_body_limit_rejects_oversized_upload_before_form_parsing(
    make_app, settings
) -> None:
    local = _settings(settings, max_upload_bytes=1024, multipart_overhead_bytes=0)
    client = TestClient(make_app(local_settings=local))
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("big.txt", b"a" * 2048, "text/plain")},
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"

    # Requests within the multipart allowance still reach validation normally.
    ok = client.post(
        "/api/v1/documents/upload",
        files={"file": ("small.txt", b"small body", "text/plain")},
    )
    assert ok.status_code == 201


def test_evaluation_pending_cap_returns_429(make_app, settings, repository, tmp_path) -> None:
    dataset_dir = tmp_path / "datasets"
    dataset_dir.mkdir()
    (dataset_dir / "mini.json").write_text(
        json.dumps(
            {
                "name": "mini",
                "version": "1.0.0",
                "description": "mini",
                "samples": [
                    {
                        "id": "q1",
                        "question": "Which database is used?",
                        "expected_answer": "PostgreSQL.",
                        "relevant_document_filenames": ["architecture.txt"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    repository.add_evaluation_run(
        EvaluationRunRecord(
            id=uuid.uuid4(),
            status="running",
            dataset_name="mini",
            dataset_version="1.0.0",
            config={"evaluation_type": "retrieval"},
        )
    )
    local = make_settings(
        storage_dir=settings.storage_dir,
        evaluation_dataset_dir=Path(dataset_dir),
        evaluation_max_pending=1,
    )
    client = TestClient(make_app(local_settings=local))
    response = client.post("/api/v1/evaluation/run", json={"dataset": "mini"})
    assert response.status_code == 429
    assert response.headers["retry-after"] == "1"
    assert response.json()["error"]["code"] == "rate_limited"
    assert repository.count_evaluation_runs_by_status("running") == 1


def test_evaluation_pending_cap_serializes_concurrent_submissions(
    make_app, settings, repository, tmp_path, monkeypatch
) -> None:
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from ragforge.api.v1 import evaluation as evaluation_route

    dataset_dir = tmp_path / "datasets"
    dataset_dir.mkdir()
    (dataset_dir / "mini.json").write_text(
        json.dumps(
            {
                "name": "mini",
                "version": "1.0.0",
                "description": "mini",
                "samples": [
                    {
                        "id": "q1",
                        "question": "Which database is used?",
                        "expected_answer": "PostgreSQL.",
                        "relevant_document_filenames": ["architecture.txt"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    local = make_settings(
        storage_dir=settings.storage_dir,
        evaluation_dataset_dir=Path(dataset_dir),
        evaluation_max_pending=1,
    )
    app = make_app(local_settings=local)

    # Keep the created run in "running" state; no background execution in this race test.
    async def _noop(**_kwargs) -> None:
        return None

    monkeypatch.setattr(evaluation_route, "run_evaluation_task_async", _noop)
    entered = threading.Event()
    release = threading.Event()
    original_add = repository.add_evaluation_run
    add_calls = 0

    def slow_add(run):
        nonlocal add_calls
        add_calls += 1
        entered.set()
        assert release.wait(timeout=5)
        return original_add(run)

    monkeypatch.setattr(repository, "add_evaluation_run", slow_add)

    def submit():
        client = TestClient(app)
        return client.post("/api/v1/evaluation/run", json={"dataset": "mini"})

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(submit)
        assert entered.wait(timeout=5)
        second = pool.submit(submit)
        time.sleep(0.2)
        release.set()
        responses = [first.result(timeout=10), second.result(timeout=10)]

    assert sorted(response.status_code for response in responses) == [202, 429]
    assert add_calls == 1
    assert repository.count_evaluation_runs_by_status("running") == 1
    limited = next(response for response in responses if response.status_code == 429)
    assert limited.headers["retry-after"] == "1"
    assert limited.json()["error"]["code"] == "rate_limited"


def test_probe_methods_exempt_but_post_to_probe_path_is_rate_limited(make_app, settings) -> None:
    local = _settings(
        settings,
        request_rate_limit_per_minute=1,
        request_rate_limit_burst=1,
    )
    client = TestClient(make_app(local_settings=local))
    assert client.get("/api/v1/documents").status_code == 200
    assert client.get("/api/v1/documents").status_code == 429

    # Safe probe methods remain exempt even after the limiter is exhausted.
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200

    # A non-probe method on a probe path must not bypass the guard.
    blocked = client.post("/health")
    assert blocked.status_code == 429
    assert int(blocked.headers["retry-after"]) >= 1
    assert blocked.json()["error"]["code"] == "rate_limited"


def test_probe_get_exempt_but_post_probe_needs_concurrency_slot(make_app, settings) -> None:
    app = make_app(local_settings=_settings(settings, max_concurrent_requests=1))
    limiter: ConcurrencyLimiter = app.state.request_concurrency
    assert limiter.try_acquire() is True
    client = TestClient(app)
    try:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200
        busy = client.post("/health")
        assert busy.status_code == 503
        assert busy.headers["retry-after"] == "1"
        assert busy.json()["error"]["code"] == "service_unavailable"
        busy_ready = client.post("/ready")
        assert busy_ready.status_code == 503
    finally:
        limiter.release()
    assert client.post("/health").status_code == 405


def test_probe_post_body_limit_applies(make_app, settings) -> None:
    local = _settings(
        settings,
        max_json_body_bytes=1024,
        request_rate_limit_per_minute=0,
    )
    client = TestClient(make_app(local_settings=local))
    response = client.post(
        "/health",
        content=b"x" * 2048,
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


def test_slow_streamed_body_times_out_with_408_and_releases_slot(settings) -> None:
    import asyncio

    from ragforge.api.middleware import RequestGuardsMiddleware

    local = _settings(settings, request_body_timeout_seconds=0.05, request_rate_limit_per_minute=0)
    concurrency = ConcurrencyLimiter(1)
    middleware = RequestGuardsMiddleware(
        _never_called_app,  # type: ignore[arg-type]
        settings=local,
        rate_limiter=TokenBucketRateLimiter(per_minute=0, burst=1),
        global_rate_limiter=TokenBucketRateLimiter(per_minute=0, burst=1),
        concurrency=concurrency,
    )
    sent: list[dict] = []

    async def slow_receive() -> dict:
        await asyncio.sleep(10)
        return {"type": "http.request", "body": b"late", "more_body": False}

    async def send(message: dict) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/chunking/preview",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 1234),
        "state": {},
    }
    asyncio.run(middleware(scope, slow_receive, send))

    start = next(message for message in sent if message["type"] == "http.response.start")
    assert start["status"] == 408
    body = b"".join(
        message.get("body", b"") for message in sent if message["type"] == "http.response.body"
    )
    assert json.loads(body)["error"]["code"] == "request_timeout"
    assert concurrency.active == 0


async def _never_called_app(scope, receive, send) -> None:
    raise AssertionError("downstream app must not be called after a body timeout")


def test_background_task_runs_after_request_concurrency_slot_released(settings) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from ragforge.api.middleware import RequestGuardsMiddleware

    local = _settings(settings, max_concurrent_requests=1, request_rate_limit_per_minute=0)
    app = FastAPI()
    limiter = ConcurrencyLimiter(local.max_concurrent_requests)
    observed: list[int] = []
    started = threading.Event()
    release = threading.Event()

    def slow_background() -> None:
        observed.append(limiter.active)
        started.set()
        assert release.wait(timeout=5)

    @app.get("/bg")
    async def background_route(background_tasks: BackgroundTasks) -> dict[str, bool]:
        background_tasks.add_task(slow_background)
        return {"ok": True}

    @app.get("/fast")
    async def fast_route() -> dict[str, bool]:
        return {"ok": True}

    app.add_middleware(
        RequestGuardsMiddleware,
        settings=local,
        rate_limiter=TokenBucketRateLimiter(per_minute=0, burst=1),
        global_rate_limiter=TokenBucketRateLimiter(per_minute=0, burst=1),
        concurrency=limiter,
    )

    with ThreadPoolExecutor(max_workers=1) as pool:
        first_client = TestClient(app)
        background_future = pool.submit(first_client.get, "/bg")
        try:
            assert started.wait(timeout=5)
            # The response body was sent before the background job ran, so the
            # request concurrency slot was already released.
            assert observed == [0]
            assert limiter.active == 0
            fast_response = TestClient(app).get("/fast")
            assert fast_response.status_code == 200
        finally:
            release.set()
        background_response = background_future.result(timeout=10)
    assert background_response.status_code == 200


def test_multipart_limit_requires_exact_media_type(settings) -> None:
    from ragforge.api.middleware import _body_limit

    local = _settings(
        settings, max_upload_bytes=20 * 1024 * 1024, max_json_body_bytes=8 * 1024 * 1024
    )
    multipart = {
        "headers": [(b"content-type", b"multipart/form-data; boundary=abc")],
    }
    assert _body_limit(multipart, local) == local.max_upload_bytes + local.multipart_overhead_bytes
    malformed = {"headers": [(b"content-type", b"multipart/form-datax")]}
    assert _body_limit(malformed, local) == local.max_json_body_bytes


def test_loggable_path_strips_unicode_line_separators() -> None:
    from ragforge.api.middleware import loggable_path

    sanitized = loggable_path("a\u2028b\u2029c\u0085d\x00e")
    assert sanitized == "a?b?c?d?e"


def test_access_log_emitted_at_response_completion_not_background_completion(settings) -> None:
    import logging
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from ragforge.api.middleware import RequestContextMiddleware

    app = FastAPI()
    started = threading.Event()
    release = threading.Event()

    def slow_background() -> None:
        started.set()
        assert release.wait(timeout=5)

    @app.get("/slow-bg")
    async def slow_bg_route(background_tasks: BackgroundTasks) -> dict[str, bool]:
        background_tasks.add_task(slow_background)
        return {"ok": True}

    app.add_middleware(RequestContextMiddleware)

    class Capture(logging.Handler):
        def __init__(self) -> None:
            super().__init__()
            self.messages: list[logging.LogRecord] = []

        def emit(self, record: logging.LogRecord) -> None:
            self.messages.append(record)

    handler = Capture()
    access_logger = logging.getLogger("ragforge.access")
    access_logger.addHandler(handler)
    access_logger.setLevel(logging.INFO)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(TestClient(app).get, "/slow-bg")
            try:
                assert started.wait(timeout=5)
                # The response body was sent and the access log emitted before
                # the background task finished.
                assert len(handler.messages) == 1
                record = handler.messages[0]
                assert record.status_code == 200  # type: ignore[attr-defined]
                assert record.duration_ms < 1000  # type: ignore[attr-defined]
            finally:
                release.set()
            response = future.result(timeout=10)
        assert response.status_code == 200
        assert len(handler.messages) == 1
    finally:
        access_logger.removeHandler(handler)


def test_ingestion_pending_cap_returns_429_and_allows_requeue(
    make_app, settings, repository, monkeypatch
) -> None:
    from ragforge.api.v1 import documents as documents_route

    async def _noop(**_kwargs) -> None:
        return None

    monkeypatch.setattr(documents_route, "run_ingestion_task_async", _noop)
    local = _settings(
        settings,
        ingestion_max_pending=1,
        request_rate_limit_per_minute=0,
    )
    client = TestClient(make_app(local_settings=local))
    document_ids: list[str] = []
    for name, body in (
        ("first.txt", b"first pending ingestion content"),
        ("second.txt", b"second pending ingestion content"),
    ):
        upload = client.post(
            "/api/v1/documents/upload",
            files={"file": (name, body, "text/plain")},
        )
        assert upload.status_code == 201
        document_ids.append(upload.json()["document"]["id"])

    first_ingest = client.post(f"/api/v1/documents/{document_ids[0]}/ingest")
    assert first_ingest.status_code == 202
    assert first_ingest.json()["status"] == "queued"

    limited = client.post(f"/api/v1/documents/{document_ids[1]}/ingest")
    assert limited.status_code == 429
    assert limited.headers["retry-after"] == "1"
    assert limited.json()["error"]["code"] == "rate_limited"
    second_document = repository.get_document(uuid.UUID(document_ids[1]))
    assert second_document is not None
    assert second_document.status == "uploaded"

    # Re-queuing a document that is already pending does not count itself
    # against the pending cap.
    requeued = client.post(f"/api/v1/documents/{document_ids[0]}/ingest")
    assert requeued.status_code == 202
    assert requeued.json()["status"] == "queued"
