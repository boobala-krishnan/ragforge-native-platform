"""Health and readiness endpoints (outside /api/v1, unauthenticated)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from ragforge import __version__

router = APIRouter(tags=["health"])


class ReadinessProbe:
    """Coalesced, briefly cached database readiness probe.

    ``/ready`` is exempt from request rate/concurrency guards so orchestrator
    probes keep working under load. Caching the result (and letting only one
    in-flight refresh run at a time) prevents unauthenticated probe spam from
    issuing a database query per request.
    """

    def __init__(
        self,
        database: object,
        *,
        ttl_seconds: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._database = database
        self._ttl_seconds = max(0.0, ttl_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._ready: bool | None = None
        self._checked_at: float | None = None
        self._refreshing = False

    def cached(self) -> bool | None:
        """Return the cached readiness verdict when still fresh, else None."""
        if self._ttl_seconds <= 0:
            return None
        now = self._clock()
        with self._lock:
            if (
                self._ready is not None
                and self._checked_at is not None
                and now - self._checked_at < self._ttl_seconds
            ):
                return self._ready
            return None

    def refresh_if_stale(self) -> bool:
        """Run one coalesced check unless another thread is already checking."""
        now = self._clock()
        with self._lock:
            if (
                self._ttl_seconds > 0
                and self._ready is not None
                and self._checked_at is not None
                and now - self._checked_at < self._ttl_seconds
            ):
                return self._ready
            if self._refreshing:
                # Concurrent callers use the last verdict (or not-ready until
                # the first check completes) instead of piling onto the DB pool.
                return bool(self._ready)
            self._refreshing = True
        ready = False
        try:
            self._database.check()  # type: ignore[attr-defined]
            ready = True
        except Exception:  # noqa: BLE001 - any probe failure means not ready (never a 500)
            # Database.check() already maps driver errors to
            # DatabaseUnavailableError; catching everything keeps /ready a
            # reliable 503 signal even if a custom probe raises unexpectedly.
            ready = False
        finally:
            with self._lock:
                self._ready = ready
                self._checked_at = self._clock()
                self._refreshing = False
        return ready

    def check(self) -> bool:
        cached = self.cached()
        if cached is not None:
            return cached
        return self.refresh_if_stale()


@router.get("/health", summary="Liveness probe")
async def health(request: Request) -> dict[str, str]:
    settings = request.app.state.settings
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": __version__,
        "environment": settings.environment,
    }


@router.get("/ready", summary="Dependency readiness probe")
async def ready(request: Request) -> JSONResponse:
    probe: ReadinessProbe = request.app.state.readiness_probe
    cached = probe.cached()
    ready_now = cached if cached is not None else await run_in_threadpool(probe.refresh_if_stale)
    if not ready_now:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "checks": {"database": "unavailable"}},
        )
    return JSONResponse(
        status_code=200,
        content={"status": "ready", "checks": {"database": "ok"}},
    )
