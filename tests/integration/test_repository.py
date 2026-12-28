"""M0 integration tests: SQLAlchemy repository against real PostgreSQL+pgvector."""

from __future__ import annotations

import os
import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.orm import sessionmaker

from ragforge.core.errors import ConflictError
from ragforge.db.records import ChunkRecord, DocumentRecord, EvaluationRunRecord
from ragforge.db.repository import RetrievalFilters
from ragforge.db.sql_repository import SqlAlchemyRepository

pytestmark = pytest.mark.integration

DIM = 1536


def _vector(index: int) -> list[float]:
    return [1.0 if i == index else 0.0 for i in range(DIM)]


@pytest.fixture
def repo(db_engine):
    from alembic import command

    from ragforge.core.config import get_settings
    from tests.integration.test_migrations import _alembic_config

    # Ensure schema exists (migrations may not have run in this process yet).
    with db_engine.connect() as conn:
        exists = conn.execute(text("SELECT to_regclass('public.chunks') IS NOT NULL")).scalar()
    if not exists:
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

    with db_engine.begin() as conn:
        conn.execute(text("TRUNCATE evaluation_runs, chunks, documents CASCADE"))

    session_factory = sessionmaker(bind=db_engine, expire_on_commit=False, future=True)
    session = session_factory()
    repository = SqlAlchemyRepository(session)
    try:
        yield repository
        session.commit()
    finally:
        session.close()


def _document(repo: SqlAlchemyRepository, checksum: str = "a" * 64) -> DocumentRecord:
    return repo.add_document(
        DocumentRecord(
            id=uuid.uuid4(),
            filename="handbook.txt",
            content_type="text/plain",
            size_bytes=42,
            checksum_sha256=checksum,
            storage_key=f"{uuid.uuid4().hex}.txt",
            status="indexed",
        )
    )


def _chunk(doc_id: uuid.UUID, index: int, vector: list[float], metadata=None) -> ChunkRecord:
    return ChunkRecord(
        id=uuid.uuid4(),
        document_id=doc_id,
        chunk_index=index,
        content=f"chunk {index} about ragforge retrieval",
        token_count=6,
        metadata=metadata or {},
        embedding=vector,
        embedding_provider="fake",
        embedding_model="fake-hash-v1",
        embedding_dimension=DIM,
    )


def test_document_crud_duplicate_checksum_and_pagination(repo: SqlAlchemyRepository) -> None:
    first = _document(repo)
    assert repo.get_document(first.id) is not None
    with pytest.raises(ConflictError):
        _document(repo)

    second = _document(repo, checksum="b" * 64)
    items, total = repo.list_documents(limit=1, offset=0)
    assert total == 2
    assert len(items) == 1
    updated = repo.update_document(first.id, status="indexed", metadata={"k": "v"})
    assert updated is not None and updated.metadata == {"k": "v"}
    assert repo.delete_document(second.id) is True
    assert repo.delete_document(second.id) is False


def test_update_document_if_status_is_atomic_conditional_update(
    repo: SqlAlchemyRepository,
) -> None:
    document = _document(repo)
    assert (
        repo.update_document_if_status(document.id, expected_status="processing", status="failed")
        is None
    )
    unchanged = repo.get_document(document.id)
    assert unchanged is not None and unchanged.status == "indexed"

    queued = repo.update_document_if_status(
        document.id,
        expected_status="indexed",
        status="processing",
        error_message=None,
        metadata={"stage": "parsing"},
    )
    assert queued is not None
    assert queued.status == "processing"
    assert queued.metadata == {"stage": "parsing"}

    # A losing task cannot overwrite a terminal state once it has moved on.
    assert (
        repo.update_document_if_status(document.id, expected_status="processing", status="failed")
        is not None
    )
    assert (
        repo.update_document_if_status(document.id, expected_status="processing", status="failed")
        is None
    )
    final = repo.get_document(document.id)
    assert final is not None and final.status == "failed"


def test_vector_search_orders_by_cosine_similarity_and_filters_in_sql(
    repo: SqlAlchemyRepository,
) -> None:
    doc_a = _document(repo, checksum="a" * 64)
    doc_b = repo.add_document(
        DocumentRecord(
            id=uuid.uuid4(),
            filename="other.txt",
            content_type="text/plain",
            size_bytes=10,
            checksum_sha256="b" * 64,
            storage_key=f"{uuid.uuid4().hex}.txt",
            status="indexed",
        )
    )
    c1 = _chunk(doc_a.id, 0, _vector(1), {"page": 1})
    c2 = _chunk(doc_a.id, 1, _vector(2), {"page": 2})
    c3 = _chunk(doc_b.id, 0, _vector(3), {"page": 1})
    repo.replace_chunks(doc_a.id, [c1, c2])
    repo.replace_chunks(doc_b.id, [c3])

    hits = repo.vector_search(
        _vector(1), embedding_model="fake-hash-v1", embedding_dimension=DIM, top_k=3
    )
    assert hits[0].chunk.id == c1.id
    assert {h.chunk.id for h in hits[1:]} == {c2.id, c3.id}
    assert hits[0].score == pytest.approx(1.0)
    assert hits[0].distance == pytest.approx(0.0)
    assert hits[0].retrieval_source == "vector"
    assert hits[0].document_filename == "handbook.txt"

    # Different embedding model must never be mixed into results.
    assert (
        repo.vector_search(
            _vector(1), embedding_model="other-model", embedding_dimension=DIM, top_k=3
        )
        == []
    )
    # Filter is applied inside SQL query.
    filtered = repo.vector_search(
        _vector(1),
        embedding_model="fake-hash-v1",
        embedding_dimension=DIM,
        top_k=3,
        filters=RetrievalFilters(document_ids=[doc_b.id]),
    )
    assert [h.chunk.id for h in filtered] == [c3.id]
    by_meta = repo.vector_search(
        _vector(1),
        embedding_model="fake-hash-v1",
        embedding_dimension=DIM,
        top_k=3,
        filters=RetrievalFilters(filenames=["handbook.txt"], metadata={"page": 2}),
    )
    assert [h.chunk.id for h in by_meta] == [c2.id]
    limited = repo.vector_search(
        _vector(1),
        embedding_model="fake-hash-v1",
        embedding_dimension=DIM,
        top_k=5,
        min_similarity=0.5,
    )
    assert [h.chunk.id for h in limited] == [c1.id]

    # Lexical search returns ts_rank_cd scores, honors filters, and isolates
    # by embedding identity.
    lexical = repo.lexical_search(
        "ragforge retrieval",
        embedding_model="fake-hash-v1",
        embedding_dimension=DIM,
        top_k=10,
    )
    assert len(lexical) == 3
    assert all(h.retrieval_source == "lexical" and h.score > 0 for h in lexical)
    assert (
        repo.lexical_search(
            "nonexistenttermxyz",
            embedding_model="fake-hash-v1",
            embedding_dimension=DIM,
            top_k=10,
        )
        == []
    )
    assert (
        repo.lexical_search(
            "ragforge retrieval",
            embedding_model="other-model",
            embedding_dimension=DIM,
            top_k=10,
        )
        == []
    )
    assert (
        repo.lexical_search(
            "ragforge retrieval",
            embedding_model="fake-hash-v1",
            embedding_dimension=DIM // 2,
            top_k=10,
        )
        == []
    )


def test_lexical_search_postgres_websearch_and_ordering(repo: SqlAlchemyRepository) -> None:
    specs = [
        ("short.txt", "alpha beta", "1" * 64),
        ("long.txt", "alpha filler filler filler filler beta", "2" * 64),
        ("only_alpha.txt", "alpha gamma", "3" * 64),
        ("delta.txt", "delta epsilon", "4" * 64),
    ]
    chunks: list[tuple[DocumentRecord, ChunkRecord]] = []
    for filename, content, checksum in specs:
        doc = repo.add_document(
            DocumentRecord(
                id=uuid.uuid4(),
                filename=filename,
                content_type="text/plain",
                size_bytes=len(content),
                checksum_sha256=checksum,
                storage_key=f"{uuid.uuid4().hex}.txt",
                status="indexed",
            )
        )
        chunk = ChunkRecord(
            id=uuid.uuid4(),
            document_id=doc.id,
            chunk_index=0,
            content=content,
            token_count=len(content.split()),
            metadata={"source": filename},
            embedding=_vector(1),
            embedding_provider="fake",
            embedding_model="fake-hash-v1",
            embedding_dimension=DIM,
        )
        repo.replace_chunks(doc.id, [chunk])
        chunks.append((doc, chunk))

    # Unquoted multi-term websearch_to_tsquery uses AND semantics.
    both = repo.lexical_search(
        "alpha beta",
        embedding_model="fake-hash-v1",
        embedding_dimension=DIM,
        top_k=10,
    )
    assert [hit.document_filename for hit in both] == ["short.txt", "long.txt"]
    assert all(hit.retrieval_source == "lexical" and hit.score > 0 for hit in both)
    assert [hit.score for hit in both] == sorted((hit.score for hit in both), reverse=True)
    assert both[0].score >= both[1].score

    # Explicit OR matches either token; matches are still ranked descending.
    either = repo.lexical_search(
        "alpha OR delta",
        embedding_model="fake-hash-v1",
        embedding_dimension=DIM,
        top_k=10,
    )
    assert {hit.document_filename for hit in either} >= {"only_alpha.txt", "delta.txt"}
    assert all(hit.retrieval_source == "lexical" for hit in either)
    scores = [hit.score for hit in either]
    assert scores == sorted(scores, reverse=True)

    # Filters and non-indexed exclusion hold on the SQL lexical leg too.
    filtered = repo.lexical_search(
        "alpha OR delta",
        embedding_model="fake-hash-v1",
        embedding_dimension=DIM,
        top_k=10,
        filters=RetrievalFilters(metadata={"source": "delta.txt"}),
    )
    assert [hit.document_filename for hit in filtered] == ["delta.txt"]


def test_chunk_replacement_and_cascade_delete(repo: SqlAlchemyRepository) -> None:
    doc = _document(repo)
    repo.replace_chunks(doc.id, [_chunk(doc.id, 0, _vector(1))])
    repo.replace_chunks(doc.id, [_chunk(doc.id, 0, _vector(2))])
    chunks = repo.list_chunks(doc.id)
    assert len(chunks) == 1
    assert chunks[0].embedding is not None and chunks[0].embedding[2] == 1.0
    assert repo.delete_document(doc.id) is True
    assert repo.list_chunks(doc.id) == []
    assert (
        repo.vector_search(
            _vector(2), embedding_model="fake-hash-v1", embedding_dimension=DIM, top_k=5
        )
        == []
    )


def test_evaluation_run_crud(repo: SqlAlchemyRepository) -> None:
    run = repo.add_evaluation_run(
        EvaluationRunRecord(
            id=uuid.uuid4(),
            status="running",
            dataset_name="sample",
            dataset_version="v1",
            config={"top_k": 5},
        )
    )
    fetched = repo.get_evaluation_run(run.id)
    assert fetched is not None and fetched.status == "running"
    updated = repo.update_evaluation_run(run.id, status="completed", results={"recall": 1.0})
    assert updated is not None and updated.results == {"recall": 1.0}
    assert repo.update_evaluation_run(uuid.uuid4(), status="failed") is None


def test_claim_token_claim_complete_and_stale_chunk_protection(
    repo: SqlAlchemyRepository,
) -> None:
    doc = repo.add_document(
        DocumentRecord(
            id=uuid.uuid4(),
            filename="claim.txt",
            content_type="text/plain",
            size_bytes=42,
            checksum_sha256="c" * 64,
            storage_key=f"{uuid.uuid4().hex}.txt",
            status="queued",
            ingest_claim_token="claim-1",
        )
    )
    assert repo.claim_document_for_ingestion(doc.id, claim_token="wrong") is None
    claimed = repo.claim_document_for_ingestion(doc.id, claim_token="claim-1")
    assert claimed is not None
    assert claimed.status == "processing" and claimed.ingest_claim_token == "claim-1"
    # A queued claim can only be consumed once.
    assert repo.claim_document_for_ingestion(doc.id, claim_token="claim-1") is None

    first_chunk = _chunk(doc.id, 0, _vector(1))
    stale = repo.complete_ingestion(
        doc.id,
        claim_token="old-claim",
        chunks=[_chunk(doc.id, 0, _vector(9))],
        status="indexed",
        ingest_claim_token=None,
    )
    assert stale is None
    assert repo.list_chunks(doc.id) == []
    still_processing = repo.get_document(doc.id)
    assert still_processing is not None and still_processing.status == "processing"

    completed = repo.complete_ingestion(
        doc.id,
        claim_token="claim-1",
        chunks=[first_chunk],
        status="indexed",
        error_message=None,
        embedding_model="fake-hash-v1",
        embedding_dimension=DIM,
        ingest_claim_token=None,
    )
    assert completed is not None
    assert completed.status == "indexed" and completed.ingest_claim_token is None
    assert [chunk.id for chunk in repo.list_chunks(doc.id)] == [first_chunk.id]

    # Requeue rotates the claim token; the superseded task cannot replace chunks.
    requeued = repo.update_document(doc.id, status="queued", ingest_claim_token="claim-2")
    assert requeued is not None and requeued.ingest_claim_token == "claim-2"
    assert repo.claim_document_for_ingestion(doc.id, claim_token="claim-1") is None
    reclaimed = repo.claim_document_for_ingestion(doc.id, claim_token="claim-2")
    assert reclaimed is not None and reclaimed.status == "processing"

    stale_chunk = _chunk(doc.id, 0, _vector(2))
    assert (
        repo.complete_ingestion(
            doc.id,
            claim_token="claim-1",
            chunks=[stale_chunk],
            status="indexed",
            ingest_claim_token=None,
        )
        is None
    )
    assert [chunk.id for chunk in repo.list_chunks(doc.id)] == [first_chunk.id]
    untouched = repo.get_document(doc.id)
    assert untouched is not None
    assert untouched.status == "processing" and untouched.ingest_claim_token == "claim-2"

    new_chunk = _chunk(doc.id, 0, _vector(3))
    finished = repo.complete_ingestion(
        doc.id,
        claim_token="claim-2",
        chunks=[new_chunk],
        status="indexed",
        ingest_claim_token=None,
    )
    assert finished is not None and finished.status == "indexed"
    assert [chunk.id for chunk in repo.list_chunks(doc.id)] == [new_chunk.id]


def test_complete_ingestion_chunk_write_failure_rolls_back_status_change(
    repo: SqlAlchemyRepository,
) -> None:
    from sqlalchemy.exc import DBAPIError

    doc = repo.add_document(
        DocumentRecord(
            id=uuid.uuid4(),
            filename="bad-vector.txt",
            content_type="text/plain",
            size_bytes=1,
            checksum_sha256="d" * 64,
            storage_key=f"{uuid.uuid4().hex}.txt",
            status="processing",
            ingest_claim_token="claim",
        )
    )
    too_short = ChunkRecord(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=0,
        content="bad vector",
        token_count=2,
        metadata={},
        embedding=[1.0, 0.0],
        embedding_provider="fake",
        embedding_model="fake-hash-v1",
        embedding_dimension=DIM,
    )
    with pytest.raises(DBAPIError):
        repo.complete_ingestion(
            doc.id,
            claim_token="claim",
            chunks=[too_short],
            status="indexed",
            ingest_claim_token=None,
        )
    # The savepoint rolled back the status update too; the doc stays owned by
    # the claim and can be marked failed or retried.
    stored = repo.get_document(doc.id)
    assert stored is not None
    assert stored.status == "processing"
    assert stored.ingest_claim_token == "claim"
    assert repo.list_chunks(doc.id) == []
    failed = repo.update_document_if_claim(
        doc.id,
        claim_token="claim",
        expected_status="processing",
        status="failed",
        error_message="bad vector",
        ingest_claim_token=None,
    )
    assert failed is not None and failed.status == "failed"


def test_count_documents_by_status_and_exclusion(repo: SqlAlchemyRepository) -> None:
    def add_doc(status: str) -> DocumentRecord:
        return repo.add_document(
            DocumentRecord(
                id=uuid.uuid4(),
                filename=f"{status}.txt",
                content_type="text/plain",
                size_bytes=1,
                checksum_sha256=uuid.uuid4().hex + uuid.uuid4().hex,
                storage_key=f"{uuid.uuid4().hex}.txt",
                status=status,
            )
        )

    queued = add_doc("queued")
    add_doc("processing")
    add_doc("uploaded")
    add_doc("indexed")
    add_doc("failed")

    assert repo.count_documents_by_status(("queued", "processing")) == 2
    assert (
        repo.count_documents_by_status(("queued", "processing"), exclude_document_id=queued.id) == 1
    )
    assert repo.count_documents_by_status(()) == 0
    assert repo.count_documents_by_status(("uploaded",)) == 1
    assert repo.count_documents_by_status(("indexed",), exclude_document_id=queued.id) == 1


def test_stale_document_and_evaluation_reaping(repo: SqlAlchemyRepository) -> None:
    def add_doc(name: str, status: str, token: str | None) -> DocumentRecord:
        return repo.add_document(
            DocumentRecord(
                id=uuid.uuid4(),
                filename=name,
                content_type="text/plain",
                size_bytes=1,
                checksum_sha256=uuid.uuid4().hex + uuid.uuid4().hex,
                storage_key=f"{uuid.uuid4().hex}.txt",
                status=status,
                ingest_claim_token=token,
            )
        )

    queued = add_doc("queued.txt", "queued", "t1")
    processing = add_doc("processing.txt", "processing", "t2")
    indexed = add_doc("indexed.txt", "indexed", None)

    assert repo.mark_stale_documents_failed(error_message="restart") == 2
    assert repo.mark_stale_documents_failed(error_message="restart") == 0
    for doc in (queued, processing):
        stored = repo.get_document(doc.id)
        assert stored is not None
        assert stored.status == "failed"
        assert stored.error_message == "restart"
        assert stored.ingest_claim_token is None
    kept = repo.get_document(indexed.id)
    assert kept is not None and kept.status == "indexed"

    running_ids = []
    for status in ("running", "running", "completed"):
        run = repo.add_evaluation_run(
            EvaluationRunRecord(
                id=uuid.uuid4(),
                status=status,
                dataset_name="sample",
                dataset_version="v1",
                config={"evaluation_type": "retrieval"},
            )
        )
        if status == "running":
            running_ids.append(run.id)
    assert repo.count_evaluation_runs_by_status("running") == 2
    assert repo.mark_stale_evaluations_failed(error_message="restart") == 2
    assert repo.count_evaluation_runs_by_status("running") == 0
    assert repo.mark_stale_evaluations_failed(error_message="restart") == 0
    for run_id in running_ids:
        run = repo.get_evaluation_run(run_id)
        assert run is not None
        assert run.status == "failed" and run.error_message == "restart"
        assert run.results is None and run.report_markdown is None
        assert run.completed_at is not None
