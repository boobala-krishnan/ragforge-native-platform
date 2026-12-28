from __future__ import annotations

from fastapi.testclient import TestClient

from ragforge.api.health import ReadinessProbe
from ragforge.core.errors import DatabaseUnavailableError
from tests.conftest import make_settings


def test_health_is_static_ok_even_when_db_down(make_app, fake_database) -> None:
    fake_database.available = False
    app = make_app(local_settings=make_settings())
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "request_id" not in body
    assert "database" not in body


def test_health_and_ready_with_available_db(make_app) -> None:
    app = make_app()
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.headers["x-content-type-options"] == "nosniff"
    assert health.headers["x-frame-options"] == "DENY"
    assert health.headers["x-request-id"]

    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json() == {"status": "ready", "checks": {"database": "ok"}}


def test_ready_returns_503_without_leaking_details(make_app, fake_database) -> None:
    fake_database.available = False
    app = make_app()
    client = TestClient(app)
    response = client.get("/ready")
    assert response.status_code == 503
    body = response.json()
    assert body == {"status": "not_ready", "checks": {"database": "unavailable"}}
    assert "postgresql" not in response.text
    assert "ragforge:ragforge" not in response.text


def test_request_id_is_echoed_when_valid(make_app) -> None:
    app = make_app()
    client = TestClient(app)
    response = client.get("/health", headers={"X-Request-ID": "req-123.abc"})
    assert response.headers["x-request-id"] == "req-123.abc"


def test_invalid_request_id_is_replaced(make_app) -> None:
    app = make_app()
    client = TestClient(app)
    response = client.get("/health", headers={"X-Request-ID": "bad id!"})
    assert response.headers["x-request-id"] != "bad id!"
    assert len(response.headers["x-request-id"]) == 32


def test_ready_caches_database_probe_between_requests(make_app, fake_database) -> None:
    app = make_app()
    client = TestClient(app)
    for _ in range(5):
        assert client.get("/ready").status_code == 200
    assert fake_database.checks == 1


def test_readiness_probe_refreshes_after_ttl_and_handles_failure() -> None:
    class FakeProbeDatabase:
        def __init__(self) -> None:
            self.available = True
            self.calls = 0

        def check(self) -> None:
            self.calls += 1
            if not self.available:
                raise DatabaseUnavailableError("Database is not reachable")

    now = [0.0]
    database = FakeProbeDatabase()
    probe = ReadinessProbe(database, ttl_seconds=1.0, clock=lambda: now[0])
    assert probe.check() is True
    assert probe.check() is True
    assert database.calls == 1

    now[0] = 2.0
    database.available = False
    assert probe.check() is False
    assert database.calls == 2
    assert probe.check() is False
    assert database.calls == 2

    now[0] = 4.0
    database.available = True
    assert probe.check() is True
    assert database.calls == 3


def test_readiness_probe_coalesces_concurrent_refresh_and_swallows_unexpected_errors() -> None:
    import threading

    class BlockingProbeDatabase:
        def __init__(self) -> None:
            self.calls = 0
            self.entered = threading.Event()
            self.release = threading.Event()
            self.failure: Exception | None = None

        def check(self) -> None:
            self.calls += 1
            self.entered.set()
            assert self.release.wait(timeout=5)
            if self.failure is not None:
                raise self.failure

    database = BlockingProbeDatabase()
    probe = ReadinessProbe(database, ttl_seconds=1.0)
    first_result: list[bool] = []
    first = threading.Thread(target=lambda: first_result.append(probe.refresh_if_stale()))
    first.start()
    try:
        assert database.entered.wait(timeout=5)
        # A concurrent caller while the first check is in flight does not start
        # another DB check and sees not-ready until the first result lands.
        assert probe.refresh_if_stale() is False
        assert database.calls == 1
    finally:
        database.release.set()
        first.join(timeout=5)
    assert first_result == [True]
    assert probe.cached() is True

    # An unexpected probe exception still reports not-ready (never a 500):
    # refresh_if_stale does not propagate it.
    database.failure = RuntimeError("unexpected driver failure")
    database.release.set()
    probe_uncached = ReadinessProbe(database, ttl_seconds=0.0)
    assert probe_uncached.refresh_if_stale() is False
    assert probe_uncached.cached() is None
