"""M6 hardening: ingestion claim token and GIN full-text index.

Revision ID: 0002_hardening
Revises: 0001_initial
Create Date: 2026-12-24
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002_hardening"
down_revision: str | None = "0001_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column("ingest_claim_token", sa.String(length=64), nullable=True),
    )
    # Expression index matching SqlAlchemyRepository.lexical_search's
    # to_tsvector('simple', content) predicate and ranking expression.
    op.execute(
        "CREATE INDEX ix_chunks_content_tsv ON chunks USING gin (to_tsvector('simple', content))"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_chunks_content_tsv")
    op.drop_column("documents", "ingest_claim_token")
