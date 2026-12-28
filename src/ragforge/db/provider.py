"""Repository providers manage session/transaction boundaries per operation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager

from ragforge.db.memory_repository import InMemoryRepository
from ragforge.db.repository import Repository
from ragforge.db.session import Database
from ragforge.db.sql_repository import SqlAlchemyRepository


class RepositoryProvider(ABC):
    """Provides a repository scope that commits/rolls back on exit."""

    @abstractmethod
    def session(self) -> Iterator[Repository]:
        """Yield a repository bound to a fresh transaction scope."""


class SqlRepositoryProvider(RepositoryProvider):
    def __init__(self, database: Database) -> None:
        self.database = database

    @contextmanager
    def session(self) -> Iterator[Repository]:
        with self.database.session() as session:
            repository = SqlAlchemyRepository(session)
            try:
                yield repository
                session.commit()
            except Exception:
                session.rollback()
                raise


class MemoryRepositoryProvider(RepositoryProvider):
    """Shares one in-memory repository across request and background scopes."""

    def __init__(self, repository: InMemoryRepository | None = None) -> None:
        self.repository = repository or InMemoryRepository()

    @contextmanager
    def session(self) -> Iterator[Repository]:
        yield self.repository
