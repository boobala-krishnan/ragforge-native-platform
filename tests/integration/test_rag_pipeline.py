"""Integration tests: ingestion -> pgvector retrieval -> grounded chat on real PostgreSQL."""

from __future__ import annotations

import dataclasses
import os
import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import text
from sqlalchemy.orm import sessionmaker

from ragforge.core.config import Settings, get_settings
from ragforge.core.storage import LocalStorage
from ragforge.db.provider import RepositoryProvider, SqlRepositoryProvider
from ragforge.db.repository import Repository, RetrievalFilters
from ragforge.db.session import Database
from ragforge.embeddings.base import EmbeddingProvider
from ragforge.embeddings.factory import build_embedding_provider
from ragforge.generation.fake import FakeLLMProvider
from ragforge.generation.service import ChatService
from ragforge.retrieval.service import RetrievalService, reciprocal_rank_fusion
from ragforge.services.documents import DocumentService
from tests.conftest import make_settings

pytestmark = pytest.mark.integration

DIM = 1536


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


@pytest.fixture
def database_settings(db_engine, tmp_path) -> Iterator[Settings]:
    _ensure_schema(db_engine)
    with db_engine.begin() as conn:
        conn.execute(text("TRUNCATE evaluation_runs, chunks, documents CASCADE"))
    settings = make_settings(
        database_url=os.environ["RAGFORGE_TEST_DATABASE_URL"],
        storage_dir=tmp_path / "uploads",
        chunk_size=80,
        chunk_overlap=10,
    )
    assert settings.embedding_dimension == DIM
    yield settings


@pytest.fixture
def provider(database_settings: Settings):
    database = Database(database_settings)
    repo_provider = SqlRepositoryProvider(database)
    try:
        yield repo_provider
    finally:
        database.dispose()


def _ingest_all(
    provider: RepositoryProvider,
    document_service: DocumentService,
    documents: dict[str, bytes],
) -> dict[str, str]:
    ids: dict[str, str] = {}
    for filename, data in documents.items():
        with provider.session() as repo:
            document, duplicate = document_service.upload(repo, data=data, filename=filename)
            assert duplicate is False
        ids[filename] = str(document.id)
        with provider.session() as repo:
            document_service.mark_queued(repo, document.id)
        with provider.session() as repo:
            result = document_service.ingest(repo, document.id)
        assert result is not None
        assert result.status == "indexed", result.error_message
    return ids


def test_end_to_end_ingestion_retrieval_and_grounded_chat(
    provider: SqlRepositoryProvider, database_settings: Settings
) -> None:
    storage = LocalStorage(database_settings.storage_path)
    embedding_provider = build_embedding_provider(database_settings)
    document_service = DocumentService(
        settings=database_settings,
        embedding_provider=embedding_provider,
        storage=storage,
    )
    retrieval_service = RetrievalService(
        settings=database_settings, embedding_provider=embedding_provider
    )
    llm = FakeLLMProvider()
    chat_service = ChatService(
        settings=database_settings,
        retrieval_service=retrieval_service,
        llm_provider=llm,
    )

    ids = _ingest_all(
        provider,
        document_service,
        {
            "vectors.txt": (
                b"pgvector stores embeddings and cosine similarity ranks nearest chunks."
            ),
            "cooking.txt": b"Banana bread recipe with cinnamon, flour, and ripe bananas.",
        },
    )
    # A registered but never-ingested document must not be retrievable.
    with provider.session() as repo:
        pending, _ = document_service.upload(
            repo, data=b"Pending pgvector embeddings document.", filename="pending.txt"
        )

    with provider.session() as repo:
        outcome = retrieval_service.search(
            repo, "pgvector embedding cosine similarity", top_k=5, min_similarity=0.1
        )
        assert outcome.results
        assert str(outcome.results[0].document_id) == ids["vectors.txt"]
        assert outcome.results[0].document_filename == "vectors.txt"
        assert outcome.results[0].retrieval_source == "vector"
        assert all(str(hit.document_id) != str(pending.id) for hit in outcome.results)
        scores = [hit.score for hit in outcome.results]
        assert scores == sorted(scores, reverse=True)
        assert abs(scores[0] - (1.0 - (outcome.results[0].distance or 0.0))) < 1e-9

        # Filters are applied in SQL against real JSONB/document columns.
        filtered = retrieval_service.search(
            repo,
            "pgvector embedding cosine similarity",
            top_k=5,
            filters=RetrievalFilters(filenames=["cooking.txt"]),
            min_similarity=None,
        )
        assert [str(hit.document_id) for hit in filtered.results] == [ids["cooking.txt"]]

        chat = chat_service.answer(
            repo,
            "pgvector embedding cosine similarity",
            top_k=5,
            min_similarity=0.1,
        )
        assert chat.abstained is False
        assert chat.abstention_reason is None
        assert chat.generation.called is True
        assert chat.citations
        assert str(chat.citations[0].document_id) == ids["vectors.txt"]
        assert chat.citations[0].source_number == 1
        assert "[1]" in chat.answer
        assert len(llm.calls) == 1

        # Zero sources after a contradictory filter must not call the LLM.
        calls_before = len(llm.calls)
        missing = chat_service.answer(
            repo,
            "pgvector embedding",
            filters=RetrievalFilters(filenames=["does-not-exist.txt"]),
        )
        assert missing.abstained is True
        assert missing.abstention_reason == "no_relevant_sources"
        assert missing.generation.called is False
        assert missing.citations == ()
        assert len(llm.calls) == calls_before

    # Re-embedding and re-ingesting replaces chunks without duplicating rows.
    with provider.session() as repo:
        doc_id = uuid.UUID(ids["vectors.txt"])
        repo.update_document(doc_id, status="uploaded")
        document_service.mark_queued(repo, doc_id)
    with provider.session() as repo:
        reingested = document_service.ingest(repo, doc_id)
        assert reingested is not None and reingested.status == "indexed"
    with provider.session() as repo:
        chunks = repo.list_chunks(doc_id)
        assert len(chunks) == 1
        assert chunks[0].embedding is not None and len(chunks[0].embedding) == DIM
        assert chunks[0].embedding_model == "fake-hash-v1"
        assert chunks[0].embedding_dimension == DIM


def test_vector_dimension_and_model_isolation_in_postgres(
    db_engine, provider: RepositoryProvider, database_settings: Settings
) -> None:
    storage = LocalStorage(database_settings.storage_path)
    embedding_provider = build_embedding_provider(database_settings)
    document_service = DocumentService(
        settings=database_settings,
        embedding_provider=embedding_provider,
        storage=storage,
    )
    _ingest_all(
        provider,
        document_service,
        {"vectors.txt": b"pgvector cosine similarity embeddings."},
    )
    retrieval_service = RetrievalService(
        settings=database_settings, embedding_provider=embedding_provider
    )

    # A different embedding model identity must never match stored vectors.
    class OtherModelProvider(EmbeddingProvider):
        name = "fake"
        model = "other-embedding-model"
        dimension = DIM

        def embed(self, texts: list[str]) -> list[list[float]]:
            return embedding_provider.embed(texts)

        def validate_vectors(self, vectors: list[list[float]], expected_count: int) -> None:
            embedding_provider.validate_vectors(vectors, expected_count)

    with provider.session() as repo:
        outcome = retrieval_service.search(repo, "pgvector cosine similarity", min_similarity=None)
        assert outcome.results
        other = RetrievalService(
            settings=database_settings, embedding_provider=OtherModelProvider()
        )
        assert other.search(repo, "pgvector cosine similarity").results == []

    # Raw SQL sanity: stored vectors are real pgvector values of configured size.
    session_factory = sessionmaker(bind=db_engine, expire_on_commit=False, future=True)
    session = session_factory()
    try:
        with session.begin():
            dims = (
                session.execute(text("SELECT vector_dims(embedding) FROM chunks")).scalars().all()
            )
            assert dims == [DIM]
    finally:
        session.close()


def test_hybrid_retrieval_rrf_rerank_and_lexical_queries_in_postgres(
    provider: SqlRepositoryProvider, database_settings: Settings
) -> None:
    storage = LocalStorage(database_settings.storage_path)
    embedding_provider = build_embedding_provider(database_settings)
    document_service = DocumentService(
        settings=database_settings,
        embedding_provider=embedding_provider,
        storage=storage,
    )
    ids = _ingest_all(
        provider,
        document_service,
        {
            "zephyr.txt": b"Zephyr quantum lantern protocols coordinate orchard telemetry beacons.",
            "vectors.txt": (
                b"pgvector stores embeddings and cosine similarity ranks nearest chunks."
            ),
            "cooking.txt": b"Banana bread recipe with cinnamon, flour, and ripe bananas.",
        },
    )
    hybrid_settings = database_settings.model_copy(
        update={
            "retrieval_strategy": "hybrid",
            "retrieval_reranker": "lexical",
            "hybrid_candidate_k": 10,
            "rrf_k": 30,
            "rerank_candidate_k": 10,
        }
    )
    service = RetrievalService(settings=hybrid_settings, embedding_provider=embedding_provider)
    query = "zephyr quantum lantern protocols"
    # A registered but never-ingested document with the same vocabulary must
    # be excluded from both lexical and vector legs.
    with provider.session() as repo:
        pending, duplicate = document_service.upload(
            repo,
            data=b"Zephyr quantum lantern pending draft document.",
            filename="pending_zephyr.txt",
        )
        assert duplicate is False

    with provider.session() as repo:
        # Real PostgreSQL full-text leg: only the rare-token document matches.
        lexical_hits = repo.lexical_search(
            query,
            embedding_model=embedding_provider.model,
            embedding_dimension=embedding_provider.dimension,
            top_k=10,
        )
        assert [hit.document_filename for hit in lexical_hits] == ["zephyr.txt"]
        assert str(pending.id) not in {str(hit.document_id) for hit in lexical_hits}
        assert lexical_hits[0].retrieval_source == "lexical"
        assert lexical_hits[0].score > 0
        assert lexical_hits[0].distance is None

        query_vector = embedding_provider.embed([query])[0]
        vector_hits = repo.vector_search(
            query_vector,
            embedding_model=embedding_provider.model,
            embedding_dimension=embedding_provider.dimension,
            top_k=10,
            min_similarity=None,
        )
        assert vector_hits and all(hit.retrieval_source == "vector" for hit in vector_hits)
        expected = reciprocal_rank_fusion(vector_hits, lexical_hits, rrf_k=30)

        order_only = service.search(
            repo,
            query,
            top_k=3,
            strategy="hybrid",
            reranker="none",
            min_similarity=None,
            hybrid_candidate_k=10,
            rrf_k=30,
        )
        assert order_only.strategy == "hybrid"
        assert order_only.reranker == "none"
        assert order_only.hybrid_candidate_k == 10
        assert order_only.rrf_k == 30
        assert [hit.chunk.id for hit in order_only.results] == [
            hit.chunk.id for hit in expected[:3]
        ]
        for got, want in zip(order_only.results, expected[:3], strict=True):
            assert got.retrieval_source == "hybrid"
            assert got.score == pytest.approx(want.score)
            assert got.distance == want.distance
            assert got.rerank_score is None
        assert str(order_only.results[0].document_id) == ids["zephyr.txt"]
        assert str(pending.id) not in {str(hit.document_id) for hit in order_only.results}
        scores = [hit.score for hit in order_only.results]
        assert scores == sorted(scores, reverse=True)
        # Shared top-ranked hits get rank-1 RRF credit from both legs.
        assert order_only.results[0].score == pytest.approx(2.0 / 31, abs=1e-9)

        # Reranker is applied over the candidate pool; base score semantics stay RRF.
        reranked = service.search(
            repo,
            query,
            top_k=2,
            strategy="hybrid",
            min_similarity=None,
            hybrid_candidate_k=10,
            rrf_k=30,
        )
        assert reranked.reranker == "lexical"
        assert reranked.results
        assert str(reranked.results[0].document_id) == ids["zephyr.txt"]
        assert reranked.results[0].rerank_score == pytest.approx(1.0)
        assert reranked.results[0].retrieval_source == "hybrid"
        assert reranked.results[0].score > 0
        rerank_scores = [hit.rerank_score for hit in reranked.results]
        assert all(score is not None for score in rerank_scores)
        assert rerank_scores == sorted(rerank_scores, reverse=True)

        # Filters apply to both real SQL legs.
        filtered = service.search(
            repo,
            query,
            top_k=5,
            strategy="hybrid",
            min_similarity=None,
            filters=RetrievalFilters(filenames=["cooking.txt"]),
        )
        assert filtered.results
        assert all(str(hit.document_id) == ids["cooking.txt"] for hit in filtered.results)
        assert all(hit.retrieval_source == "hybrid" for hit in filtered.results)

        allowed = {
            uuid.UUID(ids["vectors.txt"]),
            uuid.UUID(ids["cooking.txt"]),
        }
        filtered_docs = service.search(
            repo,
            query,
            top_k=5,
            strategy="hybrid",
            min_similarity=None,
            filters=RetrievalFilters(document_ids=list(allowed)),
        )
        assert filtered_docs.results
        assert {hit.document_id for hit in filtered_docs.results} <= allowed
        assert all(str(hit.document_id) != ids["zephyr.txt"] for hit in filtered_docs.results)

        # JSONB metadata filters also apply on both SQL legs of hybrid search.
        by_metadata = service.search(
            repo,
            query,
            top_k=5,
            strategy="hybrid",
            min_similarity=None,
            filters=RetrievalFilters(metadata={"source": "zephyr.txt"}),
        )
        assert by_metadata.results
        assert all(str(hit.document_id) == ids["zephyr.txt"] for hit in by_metadata.results)

        # websearch_to_tsquery operators/punctuation must not raise or break hybrid.
        for tricky in ('"quantum lantern" OR zephyr -bread', "!!!", "(zephyr"):
            tricky_outcome = service.search(
                repo,
                tricky,
                top_k=3,
                strategy="hybrid",
                reranker="none",
                min_similarity=None,
            )
            assert tricky_outcome.strategy == "hybrid"
            assert all(hit.retrieval_source == "hybrid" for hit in tricky_outcome.results)

        # SQL-metacharacter payloads are bound parameters in both query and filters.
        injection = "'; DROP TABLE chunks; --"
        injection_outcome = service.search(
            repo,
            injection,
            top_k=3,
            strategy="hybrid",
            min_similarity=None,
        )
        assert injection_outcome.strategy == "hybrid"
        assert all(hit.retrieval_source == "hybrid" for hit in injection_outcome.results)
        injection_filter = service.search(
            repo,
            query,
            top_k=5,
            strategy="hybrid",
            min_similarity=None,
            filters=RetrievalFilters(filenames=[injection]),
        )
        assert injection_filter.results == []
        assert (
            repo.lexical_search(
                injection,
                embedding_model=embedding_provider.model,
                embedding_dimension=embedding_provider.dimension,
                top_k=5,
            )
            == []
        )
        assert len(repo.list_chunks(uuid.UUID(ids["zephyr.txt"]))) == 1

        chat = ChatService(
            settings=hybrid_settings,
            retrieval_service=service,
            llm_provider=FakeLLMProvider(),
        ).answer(repo, query, top_k=2, min_similarity=None)
        assert chat.abstained is False
        assert chat.generation.called is True
        assert chat.citations
        assert str(chat.citations[0].document_id) == ids["zephyr.txt"]
        assert all(source.retrieval_source == "hybrid" for source in chat.sources)
        assert all(source.rerank_score is not None for source in chat.sources)
        assert chat.retrieval.reranker == "lexical"

        # Both SQL legs isolate by embedding identity: stale-model chunks are
        # excluded from lexical, vector, and hybrid results.
        zephyr_id = uuid.UUID(ids["zephyr.txt"])
        stale_chunks = [
            dataclasses.replace(chunk, embedding_model="other-embedding-model")
            for chunk in repo.list_chunks(zephyr_id)
        ]
        repo.replace_chunks(zephyr_id, stale_chunks)
        assert [
            hit.document_filename
            for hit in repo.lexical_search(
                query,
                embedding_model="other-embedding-model",
                embedding_dimension=embedding_provider.dimension,
                top_k=10,
            )
        ] == ["zephyr.txt"]
        assert (
            repo.lexical_search(
                query,
                embedding_model=embedding_provider.model,
                embedding_dimension=embedding_provider.dimension,
                top_k=10,
            )
            == []
        )
        vector_after = repo.vector_search(
            query_vector,
            embedding_model=embedding_provider.model,
            embedding_dimension=embedding_provider.dimension,
            top_k=10,
            min_similarity=None,
        )
        assert all(str(hit.document_id) != ids["zephyr.txt"] for hit in vector_after)
        hybrid_after = service.search(
            repo,
            query,
            top_k=3,
            strategy="hybrid",
            reranker="none",
            min_similarity=None,
            hybrid_candidate_k=10,
            rrf_k=30,
        )
        assert all(str(hit.document_id) != ids["zephyr.txt"] for hit in hybrid_after.results)
        assert all(hit.retrieval_source == "hybrid" for hit in hybrid_after.results)


def test_sql_repository_satisfies_runtime_protocol(provider: RepositoryProvider) -> None:
    with provider.session() as repo:
        assert isinstance(repo, Repository)
        assert not isinstance(repo, type(None))
