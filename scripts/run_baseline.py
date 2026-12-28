"""Run the repeatable RAGForge evaluation baseline on PostgreSQL + pgvector.

The default baseline uses the deterministic fake embedding and generation
providers over the checked-in sample corpus and dataset. It is a pipeline smoke
baseline: it verifies ingestion, retrieval, citation handling, deterministic
metrics, and report generation end to end. It is NOT a claim about semantic
retrieval or answer quality, and RAGAS LLM-judged metrics are not included.

Usage (from the repository root, with PostgreSQL + pgvector running):

    uv run python scripts/run_baseline.py \
        --database-url postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge

Comparable retrieval-strategy experiments use the same corpus/dataset/providers and
differ only in the explicit strategy/reranker flags (recorded in the run config):

    uv run python scripts/run_baseline.py --name fake_baseline_hybrid \
        --strategy hybrid --reranker lexical

Re-running is idempotent: sample documents are deduplicated by content checksum.
Already-indexed documents are reused only when their filename, chunking settings,
and embedding provider/model/dimension match the baseline configuration;
otherwise they are re-ingested (a same-content document with a different
filename is a hard error because dataset labels are filename-based). Outputs are
written to ``evaluation/baselines/<name>.json`` and
``evaluation/baselines/<name>.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config

from ragforge.core.config import Settings, get_settings
from ragforge.core.errors import RAGForgeError
from ragforge.core.storage import LocalStorage
from ragforge.db.provider import SqlRepositoryProvider
from ragforge.db.repository import RetrievalFilters
from ragforge.db.session import Database
from ragforge.embeddings.factory import build_embedding_provider
from ragforge.evaluation.service import EvaluationService
from ragforge.generation.factory import build_llm_provider
from ragforge.ingestion.chunking import TOKENIZER_NAME
from ragforge.ingestion.parsers import PARSER_VERSION
from ragforge.services.documents import DocumentService

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE_URL = "postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge"
DEFAULT_DATASET = "sample"
DEFAULT_NAME = "fake_baseline"
DEFAULT_K_VALUES = (1, 3, 5)
_BASELINE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$")
BASELINE_NOTE = (
    "Deterministic fake-provider smoke baseline over the checked-in sample corpus. "
    "Not a semantic retrieval or answer-quality benchmark; RAGAS LLM-judged metrics "
    "are not evaluated."
)


def _baseline_name(value: str) -> str:
    if not _BASELINE_NAME_RE.fullmatch(value):
        raise argparse.ArgumentTypeError(
            "--name must start with a letter/digit and contain only letters, digits, "
            "'.', '_' or '-'"
        )
    return value


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--database-url",
        default=os.environ.get("RAGFORGE_BASELINE_DATABASE_URL")
        or os.environ.get("RAGFORGE_DATABASE_URL")
        or DEFAULT_DATABASE_URL,
        help="PostgreSQL+pgvector SQLAlchemy URL (default: %(default)s)",
    )
    parser.add_argument(
        "--dataset", default=DEFAULT_DATASET, help="Dataset name in evaluation/datasets"
    )
    parser.add_argument(
        "--name",
        default=DEFAULT_NAME,
        type=_baseline_name,
        help="Output baseline file stem (letters, digits, '.', '_', '-')",
    )
    parser.add_argument(
        "--evaluation-type",
        choices=("retrieval", "generation", "both"),
        default="both",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "evaluation" / "baselines",
    )
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=ROOT / "evaluation" / "samples",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=ROOT / "evaluation" / "datasets",
    )
    parser.add_argument(
        "--strategy",
        choices=("vector", "hybrid"),
        default="vector",
        help="Retrieval strategy recorded in the run config (default: %(default)s)",
    )
    parser.add_argument(
        "--reranker",
        choices=("none", "lexical"),
        default="none",
        help="Reranker recorded in the run config (default: %(default)s)",
    )
    return parser.parse_args(argv)


def _apply_migrations(database_url: str) -> None:
    previous = os.environ.get("RAGFORGE_DATABASE_URL")
    os.environ["RAGFORGE_DATABASE_URL"] = database_url
    get_settings.cache_clear()
    try:
        config = Config(str(ROOT / "alembic.ini"))
        config.set_main_option(
            "script_location", str(ROOT / "src" / "ragforge" / "db" / "migrations")
        )
        command.upgrade(config, "head")
    finally:
        if previous is None:
            os.environ.pop("RAGFORGE_DATABASE_URL", None)
        else:
            os.environ["RAGFORGE_DATABASE_URL"] = previous
        get_settings.cache_clear()


def _build_settings(args: argparse.Namespace) -> Settings:
    return Settings(
        _env_file=None,
        environment="test",
        log_level="WARNING",
        database_url=args.database_url,
        storage_dir=ROOT / "data" / "uploads",
        evaluation_dataset_dir=args.dataset_dir,
        chunk_strategy="recursive",
        chunk_size=400,
        chunk_overlap=60,
        embedding_provider="fake",
        llm_provider="fake",
    )


def _document_matches_baseline(document: Any, settings: Settings, embedding_provider: Any) -> bool:
    return (
        document.status == "indexed"
        and document.parser_version == f"text:{PARSER_VERSION}"
        and document.chunk_strategy == settings.chunk_strategy
        and document.chunk_size == settings.chunk_size
        and document.chunk_overlap == settings.chunk_overlap
        and document.metadata.get("tokenizer") == TOKENIZER_NAME
        and document.embedding_provider == embedding_provider.name
        and document.embedding_model == embedding_provider.model
        and document.embedding_dimension == embedding_provider.dimension
    )


def _same_filename_other_content(repo: Any, *, filename: str, checksum_sha256: str) -> list[Any]:
    conflicts: list[Any] = []
    offset = 0
    page_size = 200
    while True:
        documents, total = repo.list_documents(limit=page_size, offset=offset)
        conflicts.extend(
            document
            for document in documents
            if document.filename == filename and document.checksum_sha256 != checksum_sha256
        )
        offset += len(documents)
        if not documents or offset >= total:
            break
    return conflicts


def _ensure_sample_corpus(
    settings: Settings,
    provider: SqlRepositoryProvider,
    embedding_provider: Any,
    samples_dir: Path,
) -> list[str]:
    storage = LocalStorage(settings.storage_path)
    documents = DocumentService(
        settings=settings, embedding_provider=embedding_provider, storage=storage
    )
    sample_files = sorted(samples_dir.glob("*.txt"))
    if not sample_files:
        raise SystemExit(f"No sample .txt documents found in {samples_dir}")
    document_ids: list[str] = []
    for path in sample_files:
        data = path.read_bytes()
        checksum = hashlib.sha256(data).hexdigest()
        with provider.session() as repo:
            conflicts = _same_filename_other_content(
                repo, filename=path.name, checksum_sha256=checksum
            )
        if conflicts:
            conflict_ids = ", ".join(str(document.id) for document in conflicts[:5])
            raise SystemExit(
                f"Sample filename {path.name!r} is already registered with different content "
                f"(document {conflict_ids}); remove the conflicting document before running "
                "the baseline"
            )
        with provider.session() as repo:
            document, duplicate = documents.upload(repo, data=data, filename=path.name)
        if duplicate and document.filename != path.name:
            raise SystemExit(
                f"Sample content for {path.name} is already registered as document "
                f"{document.id} named {document.filename!r}; remove the conflicting "
                "document before running the baseline"
            )
        reuse = duplicate and _document_matches_baseline(document, settings, embedding_provider)
        if not reuse:
            if duplicate:
                print(
                    f"  re-ingesting {path.name}: stored document does not match the "
                    "baseline configuration"
                )
            with provider.session() as repo:
                result = documents.ingest(repo, document.id)
            if result is None or result.status != "indexed":
                message = result.error_message if result is not None else "missing document"
                raise SystemExit(f"Failed to ingest sample document {path.name}: {message}")
            document = result
        document_ids.append(str(document.id))
        print(f"  sample document ready: {path.name} ({document.id})")
    return sorted(document_ids)


def run_baseline(args: argparse.Namespace) -> dict[str, Any]:
    settings = _build_settings(args)
    _apply_migrations(settings.database_url)
    embedding_provider = build_embedding_provider(settings)
    llm_provider = build_llm_provider(settings)
    database = Database(settings)
    provider = SqlRepositoryProvider(database)
    try:
        database.check()
        document_ids = _ensure_sample_corpus(
            settings, provider, embedding_provider, args.samples_dir
        )
        service = EvaluationService(
            settings=settings,
            embedding_provider=embedding_provider,
            llm_provider=llm_provider,
            dataset_dir=args.dataset_dir,
        )
        plan = service.plan_run(
            dataset=args.dataset,
            evaluation_type=args.evaluation_type,
            k_values=DEFAULT_K_VALUES,
            strategy=args.strategy,
            reranker=args.reranker,
            filters=RetrievalFilters(document_ids=[uuid.UUID(value) for value in document_ids]),
        )
        with provider.session() as repo:
            created = service.create_run(repo, plan)
        with provider.session() as repo:
            completed = service.execute_run(repo, created.id, plan)
        if completed is None:
            raise SystemExit("Evaluation run disappeared before execution")
        if completed.status != "completed":
            raise SystemExit(f"Evaluation run failed: {completed.error_message}")
        if completed.results is None or completed.report_markdown is None:
            raise SystemExit("Evaluation run completed without results or report")
        return {
            "baseline": {
                "name": args.name,
                "generated_at": datetime.now(tz=UTC).isoformat(),
                "note": BASELINE_NOTE,
                "providers": {
                    "embedding_provider": embedding_provider.name,
                    "embedding_model": embedding_provider.model,
                    "llm_provider": llm_provider.name,
                    "llm_model": llm_provider.model,
                },
            },
            "run_id": str(completed.id),
            "status": completed.status,
            "dataset_name": completed.dataset_name,
            "dataset_version": completed.dataset_version,
            "config": completed.config,
            "results": completed.results,
            "report_markdown": completed.report_markdown,
        }
    finally:
        database.dispose()


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING)
    args = _parse_args(argv)
    try:
        payload = run_baseline(args)
    except RAGForgeError as exc:
        print(f"Baseline failed: {exc.message}", file=sys.stderr)
        return 1
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{args.name}.json"
    markdown_path = output_dir / f"{args.name}.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    markdown_path.write_text(payload["report_markdown"], encoding="utf-8")

    print(f"Baseline run: {payload['run_id']} ({payload['status']})")
    print(f"Dataset: {payload['dataset_name']} version {payload['dataset_version']}")
    retrieval = payload["results"].get("retrieval")
    if retrieval:
        for k in retrieval["k_values"]:
            metrics = retrieval["aggregate"].get(str(k), {})
            summary = ", ".join(
                f"{name}={metrics.get(name, {}).get('mean')}"
                for name in ("recall", "precision", "hit_rate", "mrr", "ndcg")
            )
            print(f"  K={k}: {summary}")
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
