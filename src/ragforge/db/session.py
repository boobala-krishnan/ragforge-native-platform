"""Database engine and session lifecycle (engine creation is lazy)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from ragforge.core.config import Settings
from ragforge.core.errors import DatabaseUnavailableError


class Database:
    """Owns the SQLAlchemy engine and session factory.

    The engine is created lazily so importing the application (and running
    offline unit/API tests) does not require a PostgreSQL driver or server.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._engine: Engine | None = None
        self._session_factory: sessionmaker[Session] | None = None

    def _ensure_engine(self) -> Engine:
        if self._engine is None:
            connect_args: dict[str, object] = {}
            engine_kwargs: dict[str, object] = {
                "pool_pre_ping": True,
                "connect_args": connect_args,
                "future": True,
            }
            if self.settings.database_url.startswith("postgresql"):
                engine_kwargs.update(
                    pool_size=self.settings.db_pool_size,
                    max_overflow=self.settings.db_max_overflow,
                    pool_timeout=self.settings.db_pool_timeout_seconds,
                )
            if self.settings.database_url.startswith(("postgresql+psycopg", "postgresql+psycopg2")):
                connect_args["connect_timeout"] = self.settings.db_connect_timeout_seconds
            self._engine = create_engine(self.settings.database_url, **engine_kwargs)
            if self.settings.database_url.startswith("postgresql"):
                timeout_ms = int(self.settings.db_statement_timeout_ms)

                def _set_local_statement_timeout(conn: object) -> None:
                    # SET/SET LOCAL is transaction-scoped in PostgreSQL, so run
                    # it at the start of every SQLAlchemy transaction: a SET on
                    # raw "connect" would be rolled back by the pool reset.
                    # timeout_ms is a validated int setting (never user input).
                    conn.exec_driver_sql(  # type: ignore[attr-defined]
                        f"SET LOCAL statement_timeout = {timeout_ms}"
                    )

                event.listen(self._engine, "begin", _set_local_statement_timeout)
            self._session_factory = sessionmaker(
                bind=self._engine, expire_on_commit=False, autoflush=False, future=True
            )
        return self._engine

    @property
    def engine(self) -> Engine:
        return self._ensure_engine()

    def _factory(self) -> sessionmaker[Session]:
        self._ensure_engine()
        assert self._session_factory is not None
        return self._session_factory

    @contextmanager
    def session(self) -> Iterator[Session]:
        session = self._factory()()
        try:
            yield session
        finally:
            session.close()

    def check(self) -> None:
        """Raise DatabaseUnavailableError unless a trivial query succeeds."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
        except Exception as exc:  # noqa: BLE001 - mapped to a safe public error
            raise DatabaseUnavailableError("Database is not reachable") from exc

    def dispose(self) -> None:
        if self._engine is not None:
            self._engine.dispose()
            self._engine = None
            self._session_factory = None
