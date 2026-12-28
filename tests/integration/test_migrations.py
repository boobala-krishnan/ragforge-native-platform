"""M0 integration tests: migration round-trip and pgvector schema checks."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from sqlalchemy import text

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]


def _alembic_config():
    from alembic.config import Config

    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "src" / "ragforge" / "db" / "migrations"))
    return config


def test_migration_round_trip_creates_pgvector_schema(monkeypatch, db_engine) -> None:
    from alembic import command

    from ragforge.core.config import get_settings

    url = os.environ["RAGFORGE_TEST_DATABASE_URL"]
    monkeypatch.setenv("RAGFORGE_DATABASE_URL", url)
    get_settings.cache_clear()
    config = _alembic_config()

    command.downgrade(config, "base")
    command.upgrade(config, "head")
    get_settings.cache_clear()

    with db_engine.connect() as conn:
        ext = conn.execute(text("SELECT 1 FROM pg_extension WHERE extname='vector'")).scalar()
        assert ext == 1
        tables = set(
            conn.execute(
                text("SELECT tablename FROM pg_tables WHERE schemaname='public'")
            ).scalars()
        )
        assert {"documents", "chunks", "evaluation_runs", "alembic_version"} <= tables
        coltype = conn.execute(
            text(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid='chunks'::regclass AND attname='embedding'"
            )
        ).scalar()
        assert coltype == "vector(1536)"
        claim_column = conn.execute(
            text(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name='documents' AND column_name='ingest_claim_token'"
            )
        ).scalar()
        assert claim_column == "ingest_claim_token"
        indexdef = conn.execute(
            text(
                "SELECT indexdef FROM pg_indexes "
                "WHERE schemaname='public' AND indexname='ix_chunks_content_tsv'"
            )
        ).scalar()
        assert indexdef is not None
        assert "USING gin" in indexdef
        assert "to_tsvector('simple'::regconfig, content)" in indexdef


def test_gin_fulltext_index_serves_lexical_predicate_and_migration_downgrades(
    monkeypatch, db_engine
) -> None:
    from alembic import command

    from ragforge.core.config import get_settings

    url = os.environ["RAGFORGE_TEST_DATABASE_URL"]
    monkeypatch.setenv("RAGFORGE_DATABASE_URL", url)
    get_settings.cache_clear()
    config = _alembic_config()
    try:
        command.downgrade(config, "base")
        command.upgrade(config, "head")

        with db_engine.connect() as conn:
            conn.execute(text("SET LOCAL enable_seqscan = off"))
            plan = "\n".join(
                conn.execute(
                    text(
                        "EXPLAIN SELECT id FROM chunks "
                        "WHERE to_tsvector('simple', content) @@ "
                        "websearch_to_tsquery('simple', 'alpha')"
                    )
                ).scalars()
            )
        assert "ix_chunks_content_tsv" in plan

        command.downgrade(config, "0001_initial")
        with db_engine.connect() as conn:
            assert (
                conn.execute(text("SELECT to_regclass('public.ix_chunks_content_tsv')")).scalar()
                is None
            )
            assert (
                conn.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_name='documents' AND column_name='ingest_claim_token'"
                    )
                ).scalar()
                is None
            )

        command.upgrade(config, "head")
        with db_engine.connect() as conn:
            assert (
                conn.execute(text("SELECT to_regclass('public.ix_chunks_content_tsv')")).scalar()
                is not None
            )
    finally:
        command.upgrade(config, "head")
        get_settings.cache_clear()
