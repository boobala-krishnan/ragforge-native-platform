"""M6 hardening integration checks against real PostgreSQL+pgvector."""

from __future__ import annotations

import os
import time

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from ragforge.core.config import Settings
from ragforge.db.session import Database

pytestmark = pytest.mark.integration


def test_database_applies_transaction_local_statement_timeout() -> None:
    settings = Settings(
        _env_file=None,
        database_url=os.environ["RAGFORGE_TEST_DATABASE_URL"],
        db_statement_timeout_ms=200,
    )
    database = Database(settings)
    try:
        with database.session() as session:
            assert session.execute(text("SHOW statement_timeout")).scalar() == "200ms"

        started = time.monotonic()
        with pytest.raises(DBAPIError) as exc_info, database.session() as session:
            session.execute(text("SELECT pg_sleep(2)"))
        elapsed = time.monotonic() - started
        assert "statement timeout" in str(exc_info.value)
        assert elapsed < 1.5

        # The next transaction on a pooled/reused connection still gets the
        # timeout configured (transaction-local SET LOCAL is re-applied).
        with database.session() as session:
            assert session.execute(text("SHOW statement_timeout")).scalar() == "200ms"
    finally:
        database.dispose()
