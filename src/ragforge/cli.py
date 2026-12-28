"""Minimal command-line entry point for RAGForge."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _migrate() -> int:
    from alembic import command
    from alembic.config import Config

    config_path = Path(__file__).resolve().parents[2] / "alembic.ini"
    if not config_path.exists():
        config_path = Path.cwd() / "alembic.ini"
    config = Config(str(config_path))
    command.upgrade(config, "head")
    return 0


def _serve(host: str | None, port: int | None, reload: bool) -> int:
    import uvicorn

    from ragforge.core.config import get_settings

    settings = get_settings()
    uvicorn.run(
        "ragforge.main:app",
        host=host or settings.host,
        port=port or settings.port,
        reload=reload,
        # Access logs are emitted by RequestContextMiddleware without query strings.
        access_log=False,
    )
    return 0


def _reap() -> int:
    from ragforge.core.config import get_settings
    from ragforge.db.provider import SqlRepositoryProvider
    from ragforge.db.session import Database
    from ragforge.services.tasks import reap_orphaned_tasks

    settings = get_settings()
    database = Database(settings)
    try:
        counts = reap_orphaned_tasks(SqlRepositoryProvider(database))
    finally:
        database.dispose()
    print(f"Reaped stale documents={counts['documents']} evaluations={counts['evaluations']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ragforge", description="RAGForge CLI")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("migrate", help="Apply Alembic migrations to head")
    sub.add_parser("reap", help="Fail documents/evaluations left queued or running")
    serve = sub.add_parser("serve", help="Start the API server")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    serve.add_argument("--reload", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "migrate":
        return _migrate()
    if args.command == "reap":
        return _reap()
    if args.command == "serve":
        return _serve(args.host, args.port, args.reload)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
