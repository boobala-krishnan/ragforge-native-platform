"""Shared pytest fixtures and helpers."""

from __future__ import annotations

from typing import Any

import pytest

from ragforge.core.config import Settings
from ragforge.core.errors import DatabaseUnavailableError
from ragforge.db.memory_repository import InMemoryRepository
from ragforge.main import create_app


class FakeDatabase:
    """Stand-in for the Database dependency in API tests."""

    def __init__(self, *, available: bool = True) -> None:
        self.available = available
        self.checks = 0

    def check(self) -> None:
        self.checks += 1
        if not self.available:
            raise DatabaseUnavailableError("Database is not reachable")

    def dispose(self) -> None:
        return None


def make_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "environment": "test",
        "database_url": "postgresql+psycopg://ragforge:ragforge@localhost:5432/ragforge_test",
        "log_level": "WARNING",
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return make_settings(storage_dir=tmp_path / "uploads")


@pytest.fixture
def repository() -> InMemoryRepository:
    return InMemoryRepository()


@pytest.fixture
def fake_database() -> FakeDatabase:
    return FakeDatabase()


@pytest.fixture
def make_app(settings: Settings, repository: InMemoryRepository, fake_database: FakeDatabase):
    def _make_app(
        *,
        local_settings: Settings | None = None,
        database: Any = None,
        llm_provider: Any = None,
        embedding_provider: Any = None,
        ragas_adapter: Any = None,
    ):
        app_settings = local_settings or settings
        return create_app(
            app_settings,
            database=database or fake_database,
            repository=repository,
            llm_provider=llm_provider,
            embedding_provider=embedding_provider,
            ragas_adapter=ragas_adapter,
        )

    return _make_app
