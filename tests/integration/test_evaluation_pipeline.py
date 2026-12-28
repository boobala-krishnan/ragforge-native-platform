"""Integration tests: evaluation persistence over real PostgreSQL/pgvector."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from ragforge.core.config import Settings, get_settings
from ragforge.core.storage import LocalStorage
from ragforge.db.provider import SqlRepositoryProvider
from ragforge.db.session import Database
from ragforge.embeddings.base import EmbeddingProvider
from ragforge.embeddings.factory import build_embedding_provider
from ragforge.evaluation.ragas_adapter import RagasAdapter
from ragforge.evaluation.service import EvaluationService
from ragforge.generation.fake import FakeLLMProvider
from ragforge.main import create_app
from ragforge.services.documents import DocumentService
from tests.conftest import make_settings

pytestmark = pytest.mark.integration

SAMPLE_DOCS = {
    "architecture.txt": (
        b"RAGForge uses PostgreSQL with the pgvector extension for vector storage. "
        b"Supported uploads include PDF, DOCX, TXT, Markdown, HTML, and CSV."
    ),
    "retrieval.txt": (
        b"Vector retrieval score is cosine similarity computed as one minus cosine distance. "
        b"Chunks from a different embedding model are filtered in the database query."
    ),
    "cooking.txt": b"Banana bread with cinnamon, flour, sugar, and ripe bananas.",
}

DATASET = {
    "name": "pg_eval",
    "version": "1.0.0",
    "description": "PostgreSQL evaluation integration dataset",
    "samples": [
        {
            "id": "q-db",
            "question": "Which database and extension does RAGForge use for vectors?",
            "expected_answer": "PostgreSQL with the pgvector extension.",
            "relevant_document_filenames": ["architecture.txt"],
        },
        {
            "id": "q-score",
            "question": "How is the vector retrieval score computed from distance?",
            "expected_answer": "Cosine similarity computed as one minus distance.",
            "relevant_document_filenames": ["retrieval.txt"],
        },
        {
            "id": "q-bread",
            "question": "What ingredients go into banana bread?",
            "expected_answer": "Bananas, cinnamon, flour, and sugar.",
            "relevant_document_filenames": ["cooking.txt"],
        },
    ],
}


def _ensure_schema(db_engine) -> None:
    from alembic import command

    from tests.integration.test_migrations import _alembic_config

    with db_engine.connect() as conn:
        exists = conn.execute(text("SELECT to_regclass('public.chunks') IS NOT NULL")).scalar()
    if exists:
        return
    old = os.environ.get("RAGFORGE_DATABASE_URL")
    os.environ["RAGFORGE_DATABASE_URL"] = os.environ["RAGFORGE_TEST_DATABASE_URL"]
    get_settings.cache_clear()
    try:
        command.upgrade(_alembic_config(), "head")
    finally:
        if old is None:
            os.environ.pop("RAGFORGE_DATABASE_URL", None)
        else:
            os.environ["RAGFORGE_DATABASE_URL"] = old
        get_settings.cache_clear()


def _write_dataset(directory: Path, payload: dict | None = None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "pg_eval.json").write_text(json.dumps(payload or DATASET), encoding="utf-8")


@pytest.fixture
def eval_settings(db_engine, tmp_path) -> Iterator[Settings]:
    _ensure_schema(db_engine)
    with db_engine.begin() as conn:
        conn.execute(text("TRUNCATE evaluation_runs, chunks, documents CASCADE"))
    settings = make_settings(
        database_url=os.environ["RAGFORGE_TEST_DATABASE_URL"],
        storage_dir=tmp_path / "uploads",
        evaluation_dataset_dir=tmp_path / "datasets",
        chunk_size=80,
        chunk_overlap=10,
    )
    assert settings.embedding_dimension == 1536
    yield settings
    with db_engine.begin() as conn:
        conn.execute(text("TRUNCATE evaluation_runs, chunks, documents CASCADE"))


@pytest.fixture
def pg_provider(eval_settings: Settings):
    database = Database(eval_settings)
    provider = SqlRepositoryProvider(database)
    try:
        yield provider
    finally:
        database.dispose()


def _ingest_corpus(eval_settings: Settings, provider: SqlRepositoryProvider) -> None:
    storage = LocalStorage(eval_settings.storage_path)
    embedding_provider = build_embedding_provider(eval_settings)
    service = DocumentService(
        settings=eval_settings,
        embedding_provider=embedding_provider,
        storage=storage,
    )
    for filename, data in SAMPLE_DOCS.items():
        with provider.session() as repo:
            document, duplicate = service.upload(repo, data=data, filename=filename)
            assert duplicate is False
        with provider.session() as repo:
            service.mark_queued(repo, document.id)
        with provider.session() as repo:
            indexed = service.ingest(repo, document.id)
        assert indexed is not None and indexed.status == "indexed", indexed.error_message


def test_evaluation_service_persists_results_and_failures_in_postgres(
    db_engine, eval_settings: Settings, pg_provider: SqlRepositoryProvider, tmp_path: Path
) -> None:
    _write_dataset(eval_settings.evaluation_dataset_path)
    _ingest_corpus(eval_settings, pg_provider)
    embedding_provider = build_embedding_provider(eval_settings)
    llm = FakeLLMProvider()

    def runner(rows, _llm, _embeddings):
        return {
            "scores": {
                "faithfulness": 0.5,
                "response_relevancy": 0.25,
                "llm_context_precision_with_reference": 0.75,
                "llm_context_recall": 0.5,
                "factual_correctness": 1.0,
            },
            "per_sample": [{"faithfulness": 0.5} for _row in rows],
        }

    service = EvaluationService(
        settings=eval_settings,
        embedding_provider=embedding_provider,
        llm_provider=llm,
        ragas_adapter=RagasAdapter(runner=runner),
    )
    plan = service.plan_run(
        dataset="pg_eval",
        evaluation_type="both",
        k_values=[1, 3],
        use_ragas=True,
    )
    with pg_provider.session() as repo:
        created = service.create_run(repo, plan)
    with pg_provider.session() as repo:
        completed = service.execute_run(repo, created.id, plan)
    assert completed is not None
    assert completed.status == "completed"
    assert completed.completed_at is not None
    assert completed.error_message is None
    assert completed.report_markdown is not None

    # Reload in a brand new session to prove JSONB persistence, not identity-map reuse.
    with pg_provider.session() as repo:
        stored = service.get_run(repo, created.id)
    assert stored.status == "completed"
    assert stored.dataset_name == "pg_eval"
    assert stored.dataset_version == "1.0.0"
    assert stored.config["evaluation_type"] == "both"
    assert stored.config["k_values"] == [1, 3]
    assert stored.config["retrieval"]["embedding_model"] == "fake-hash-v1"
    assert stored.config["ragas"]["requested"] is True
    assert stored.config["ragas"]["adapter"] == "ragas"
    assert stored.config["ragas"]["transport"] == "injected_runner"
    assert stored.config["ragas"]["evaluator_llm"] is None
    assert "ragas_version" in stored.config["ragas"]
    assert stored.report_markdown == completed.report_markdown
    assert "### RAGAS metrics (LLM-judged)" in stored.report_markdown

    results = stored.results
    assert results is not None
    assert results["run_id"] == str(created.id)
    assert results["metrics_kind"] == {
        "retrieval": "deterministic",
        "generation_deterministic": "deterministic",
        "generation_ragas": "llm_judged",
    }
    retrieval = results["retrieval"]
    assert [entry["id"] for entry in retrieval["per_query"]] == ["q-db", "q-score", "q-bread"]
    for entry, filename in zip(
        retrieval["per_query"],
        ["architecture.txt", "retrieval.txt", "cooking.txt"],
        strict=True,
    ):
        assert entry["retrieved"][0]["filename"] == filename
        assert entry["metrics"]["1"]["hit_rate"] == 1.0
    generation = results["generation"]
    assert generation["deterministic"]["answered_samples"] == 3
    assert generation["ragas"]["provenance"]["transport"] == "injected_runner"
    assert generation["ragas"]["skipped_sample_ids"] == []
    assert generation["ragas"]["skipped_count"] == 0
    assert generation["ragas"]["scores"]["answer_correctness"] == 1.0
    assert [row["sample_id"] for row in generation["ragas"]["per_sample"]] == [
        "q-db",
        "q-score",
        "q-bread",
    ]

    # Failed runs persist a safe error message and remain queryable.
    class FailingProvider(EmbeddingProvider):
        name = "fake"
        model = "fake-hash-v1"

        def __init__(self) -> None:
            self.dimension = 1536

        def embed(self, texts):
            from ragforge.core.errors import ProviderError

            raise ProviderError("Embedding provider failed after retries")

    failure_plan = service.plan_run(dataset="pg_eval", evaluation_type="retrieval")
    with pg_provider.session() as repo:
        failed_created = service.create_run(repo, failure_plan)
    failing_service = EvaluationService(
        settings=eval_settings,
        embedding_provider=FailingProvider(),
        llm_provider=llm,
    )
    with pg_provider.session() as repo:
        failed = failing_service.execute_run(repo, failed_created.id, failure_plan)
    assert failed is not None and failed.status == "failed"
    with pg_provider.session() as repo:
        reloaded = service.get_run(repo, failed_created.id)
    assert reloaded.status == "failed"
    assert reloaded.results is None
    assert reloaded.report_markdown is None
    assert reloaded.error_message == "Embedding provider failed after retries"
    assert reloaded.completed_at is not None

    # Config is stored as JSONB and queryable with PostgreSQL operators.
    with db_engine.connect() as conn:
        count = conn.execute(
            text(
                "SELECT count(*) FROM evaluation_runs "
                "WHERE config->'retrieval'->>'embedding_model' = 'fake-hash-v1'"
            )
        ).scalar()
        assert count == 2
        statuses = (
            conn.execute(text("SELECT status FROM evaluation_runs ORDER BY created_at"))
            .scalars()
            .all()
        )
        assert sorted(statuses) == ["completed", "failed"]


def test_evaluation_api_end_to_end_on_postgres(
    eval_settings: Settings, pg_provider: SqlRepositoryProvider
) -> None:
    _write_dataset(eval_settings.evaluation_dataset_path)
    database = Database(eval_settings)
    try:
        app = create_app(
            eval_settings,
            database=database,
            repository_provider=pg_provider,
            ragas_adapter=RagasAdapter(
                runner=lambda rows, _llm, _emb: {
                    "scores": {"faithfulness": 0.8},
                    "per_sample": [{"faithfulness": 0.8} for _row in rows],
                }
            ),
        )
        client = TestClient(app)
        document_ids: dict[str, str] = {}
        for filename, data in SAMPLE_DOCS.items():
            upload = client.post(
                "/api/v1/documents/upload",
                files={"file": (filename, data, "application/octet-stream")},
            )
            assert upload.status_code == 201, upload.text
            document_id = upload.json()["document"]["id"]
            document_ids[filename] = document_id
            assert client.post(f"/api/v1/documents/{document_id}/ingest").status_code == 202
            status = client.get(f"/api/v1/documents/{document_id}/status").json()
            assert status["status"] == "indexed", status

        response = client.post(
            "/api/v1/evaluation/run",
            json={
                "dataset": "pg_eval",
                "evaluation_type": "both",
                "k_values": [1, 3],
                "use_ragas": True,
            },
        )
        assert response.status_code == 202, response.text
        run_id = uuid.UUID(response.json()["run_id"])

        fetched = client.get(f"/api/v1/evaluation/results/{run_id}")
        assert fetched.status_code == 200, fetched.text
        body = fetched.json()
        assert body["status"] == "completed", body
        assert body["dataset_name"] == "pg_eval"
        assert body["dataset_version"] == "1.0.0"
        assert body["evaluation_type"] == "both"
        assert body["error_message"] is None
        assert body["config"]["retrieval"]["embedding_model"] == "fake-hash-v1"
        assert body["config"]["generation"]["provider"] == "fake"
        assert body["config"]["generation"]["prompt_version"] == "grounded-v1"

        results = body["results"]
        assert results["metrics_kind"]["generation_ragas"] == "llm_judged"
        retrieval = results["retrieval"]
        assert retrieval["metrics_kind"] == "deterministic"
        for entry, filename in zip(
            retrieval["per_query"],
            ["architecture.txt", "retrieval.txt", "cooking.txt"],
            strict=True,
        ):
            assert entry["retrieved"][0]["filename"] == filename
            assert entry["retrieved"][0]["document_id"] == document_ids[filename]
            assert entry["metrics"]["1"]["hit_rate"] == 1.0
        generation = results["generation"]
        assert generation["deterministic"]["samples"] == 3
        assert generation["deterministic"]["llm_calls"] == 3
        assert generation["ragas"]["evaluated"] is True
        assert generation["ragas"]["scores"]["faithfulness"] == 0.8
        assert "### RAGAS metrics (LLM-judged)" in body["report_markdown"]

        # Results are persisted in PostgreSQL, not only in memory.
        with pg_provider.session() as repo:
            stored = repo.get_evaluation_run(run_id)
        assert stored is not None
        assert stored.status == "completed"
        assert stored.results is not None
        assert stored.results["run_id"] == str(run_id)
    finally:
        database.dispose()
