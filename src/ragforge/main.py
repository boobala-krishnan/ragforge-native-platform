"""FastAPI application factory."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from threading import BoundedSemaphore

from fastapi import FastAPI, Request
from starlette.concurrency import run_in_threadpool

from ragforge import __version__
from ragforge.api.errors import register_exception_handlers
from ragforge.api.health import ReadinessProbe
from ragforge.api.health import router as health_router
from ragforge.api.middleware import RequestContextMiddleware, RequestGuardsMiddleware
from ragforge.api.v1.router import router as api_router
from ragforge.core.config import Settings, get_settings
from ragforge.core.logging import configure_logging
from ragforge.core.rate_limit import ConcurrencyLimiter, TokenBucketRateLimiter
from ragforge.core.storage import LocalStorage
from ragforge.db.memory_repository import InMemoryRepository
from ragforge.db.provider import (
    MemoryRepositoryProvider,
    RepositoryProvider,
    SqlRepositoryProvider,
)
from ragforge.db.session import Database
from ragforge.embeddings.base import EmbeddingProvider
from ragforge.embeddings.factory import build_embedding_provider
from ragforge.evaluation.ragas_adapter import RagasAdapter
from ragforge.generation.base import LLMProvider
from ragforge.generation.factory import build_llm_provider
from ragforge.services.tasks import reap_orphaned_tasks

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    database: Database | None = None,
    repository: InMemoryRepository | None = None,
    repository_provider: RepositoryProvider | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    llm_provider: LLMProvider | None = None,
    storage: LocalStorage | None = None,
    ragas_adapter: RagasAdapter | None = None,
) -> FastAPI:
    """Build the FastAPI app.

    Tests may inject an in-memory repository or a custom repository provider.
    Production uses PostgreSQL through ``SqlRepositoryProvider``.
    """
    settings = settings or get_settings()
    configure_logging(settings)

    db = database or Database(settings)
    if repository is not None:
        provider: RepositoryProvider = MemoryRepositoryProvider(repository)
    elif repository_provider is not None:
        provider = repository_provider
    else:
        provider = SqlRepositoryProvider(db)

    docs_enabled = settings.debug or settings.environment != "production"

    @asynccontextmanager
    async def lifespan(_app: FastAPI):  # type: ignore[no-untyped-def]
        if settings.reap_stale_tasks_on_startup:
            try:
                counts = await run_in_threadpool(reap_orphaned_tasks, provider)
                if counts["documents"] or counts["evaluations"]:
                    logger.info(
                        "Reaped %d stale document(s) and %d stale evaluation run(s) on startup",
                        counts["documents"],
                        counts["evaluations"],
                    )
            except Exception as exc:  # noqa: BLE001 - startup must not crash on reaper failure
                logger.warning("Could not reap orphaned tasks on startup (%s)", type(exc).__name__)
        yield

    app = FastAPI(
        lifespan=lifespan,
        title=settings.app_name,
        version=__version__,
        description=(
            "RAGForge native RAG platform API. "
            "MVP authentication is an optional shared API key; do not expose "
            "publicly without adding real authentication and authorization."
        ),
        docs_url="/docs" if docs_enabled else None,
        redoc_url="/redoc" if docs_enabled else None,
        openapi_url="/openapi.json" if docs_enabled else None,
    )
    app.state.settings = settings
    app.state.database = db
    app.state.readiness_probe = ReadinessProbe(db, ttl_seconds=settings.readiness_cache_seconds)
    app.state.repo_provider = provider
    app.state.repository_injected = repository is not None
    app.state.embedding_provider = embedding_provider or build_embedding_provider(settings)
    app.state.llm_provider = llm_provider or build_llm_provider(settings)
    app.state.ragas_adapter = ragas_adapter
    app.state.storage = storage or LocalStorage(settings.storage_path)
    rate_limiter = TokenBucketRateLimiter(
        per_minute=settings.request_rate_limit_per_minute,
        burst=settings.request_rate_limit_burst,
    )
    global_rate_limiter = TokenBucketRateLimiter(
        per_minute=settings.request_global_rate_limit_per_minute,
        burst=settings.request_global_rate_limit_burst,
        max_keys=1,
    )
    request_concurrency = ConcurrencyLimiter(settings.max_concurrent_requests)
    app.state.rate_limiter = rate_limiter
    app.state.global_rate_limiter = global_rate_limiter
    app.state.request_concurrency = request_concurrency
    app.state.ingestion_slots = BoundedSemaphore(settings.max_concurrent_ingestions)
    app.state.evaluation_slots = BoundedSemaphore(settings.max_concurrent_evaluations)

    # Order matters: RequestContextMiddleware is outermost so guard responses
    # still receive request IDs, security headers, and access logs.
    app.add_middleware(
        RequestGuardsMiddleware,
        settings=settings,
        rate_limiter=rate_limiter,
        global_rate_limiter=global_rate_limiter,
        concurrency=request_concurrency,
    )
    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(api_router, prefix=settings.api_prefix)

    @app.get("/", include_in_schema=False)
    def root(request: Request) -> dict[str, str]:
        return {"service": settings.app_name, "version": __version__, "docs": "/docs"}

    return app


app = create_app()
