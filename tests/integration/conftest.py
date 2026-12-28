"""Integration test helpers and PostgreSQL+pgvector gating.

Policy (so DB tests cannot silently disappear):
- RAGFORGE_TEST_DATABASE_URL unset -> integration tests skip with a reason,
  unless RAGFORGE_REQUIRE_INTEGRATION=1, in which case collection fails.
- URL set but unreachable or pgvector missing -> the session fixture FAILS.
No SQLite substitute is used for pgvector behavior.
"""

from __future__ import annotations

import os

import pytest
from sqlalchemy import create_engine, text

TEST_DATABASE_URL = os.getenv("RAGFORGE_TEST_DATABASE_URL")
REQUIRE_INTEGRATION = os.getenv("RAGFORGE_REQUIRE_INTEGRATION") == "1"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if TEST_DATABASE_URL:
        return
    if REQUIRE_INTEGRATION:
        pytest.exit(
            "RAGFORGE_REQUIRE_INTEGRATION=1 but RAGFORGE_TEST_DATABASE_URL is not set",
            returncode=1,
        )
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(
                pytest.mark.skip(
                    reason="RAGFORGE_TEST_DATABASE_URL not set; real PostgreSQL+pgvector required"
                )
            )


@pytest.fixture(scope="session")
def db_engine():
    if not TEST_DATABASE_URL:
        pytest.fail("RAGFORGE_TEST_DATABASE_URL is not configured")
    engine = create_engine(TEST_DATABASE_URL, pool_pre_ping=True, future=True)
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            has_vector = conn.execute(
                text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
            ).scalar()
            if not has_vector:
                # Try to install it once; migrations also do this.
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                conn.commit()
    except Exception as exc:  # noqa: BLE001 - fail loudly, never skip
        pytest.fail(f"PostgreSQL+pgvector test database is not usable: {type(exc).__name__}")
    yield engine
    engine.dispose()
