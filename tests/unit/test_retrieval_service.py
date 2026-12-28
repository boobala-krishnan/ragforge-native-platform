from __future__ import annotations

import uuid

import pytest

from ragforge.api.schemas.retrieval import RetrievalFilterRequest
from ragforge.core.errors import AppValidationError, ProviderError
from ragforge.db.memory_repository import InMemoryRepository
from ragforge.db.records import ChunkRecord, DocumentRecord
from ragforge.db.repository import RetrievalFilters
from ragforge.embeddings.base import EmbeddingProvider
from ragforge.embeddings.fake import FakeEmbeddingProvider
from ragforge.retrieval.service import RetrievalService
from tests.conftest import make_settings

DIM = 32


class RecordingEmbeddingProvider(EmbeddingProvider):
    """Wraps a provider to count calls and optionally fail."""

    name = "recording"
    model = "fake-hash-v1"

    def __init__(self, *, dimension: int = DIM, fail: bool = False) -> None:
        self.inner = FakeEmbeddingProvider(dimension=dimension, model="fake-hash-v1")
        self.dimension = dimension
        self.fail = fail
        self.calls: list[list[str]] = []

    def embed(self, texts):
        self.calls.append(list(texts))
        if self.fail:
            raise ProviderError("provider down")
        return self.inner.embed(texts)


def test_filter_filenames_are_trimmed_and_control_chars_rejected() -> None:
    filters = RetrievalFilterRequest(filenames=[" notes.txt ", "other.txt"])
    assert filters.filenames == ["notes.txt", "other.txt"]
    with pytest.raises(ValueError):
        RetrievalFilterRequest(filenames=["   "])
    with pytest.raises(ValueError):
        RetrievalFilterRequest(filenames=["bad\x7fname.txt"])


def _settings(**overrides):
    defaults: dict[str, object] = {
        "embedding_dimension": DIM,
        "retrieval_top_k": 3,
        "retrieval_max_top_k": 10,
    }
    defaults.update(overrides)
    return make_settings(**defaults)


def _seed(repo: InMemoryRepository, provider: EmbeddingProvider):
    doc_a = repo.add_document(
        DocumentRecord(
            id=uuid.uuid4(),
            filename="vectors.txt",
            content_type="text/plain",
            size_bytes=100,
            checksum_sha256="a" * 64,
            storage_key=f"{uuid.uuid4().hex}.txt",
            status="indexed",
            metadata={"category": "core"},
        )
    )
    doc_b = repo.add_document(
        DocumentRecord(
            id=uuid.uuid4(),
            filename="cooking.txt",
            content_type="text/plain",
            size_bytes=100,
            checksum_sha256="b" * 64,
            storage_key=f"{uuid.uuid4().hex}.txt",
            status="indexed",
            metadata={"category": "other"},
        )
    )
    doc_pending = repo.add_document(
        DocumentRecord(
            id=uuid.uuid4(),
            filename="pending.txt",
            content_type="text/plain",
            size_bytes=100,
            checksum_sha256="c" * 64,
            storage_key=f"{uuid.uuid4().hex}.txt",
            status="uploaded",
        )
    )
    contents = [
        (doc_a, "pgvector cosine similarity ranks embeddings for retrieval", {"page": 1}),
        (doc_a, "hybrid search combines lexical and vector candidates", {"page": 2}),
        (doc_b, "banana bread recipe with cinnamon and sugar", {"page": 1}),
        (doc_pending, "pgvector pending document not yet indexed", {"page": 1}),
    ]
    vectors = provider.embed([content for _, content, _ in contents])
    chunks: dict[uuid.UUID, list[ChunkRecord]] = {}
    for (doc, content, metadata), vector in zip(contents, vectors, strict=True):
        chunk = ChunkRecord(
            id=uuid.uuid4(),
            document_id=doc.id,
            chunk_index=len(chunks.get(doc.id, [])),
            content=content,
            token_count=len(content.split()),
            metadata=metadata,
            embedding=vector,
            embedding_provider=provider.name,
            embedding_model=provider.model,
            embedding_dimension=provider.dimension,
        )
        chunks.setdefault(doc.id, []).append(chunk)
    for doc_id, records in chunks.items():
        repo.replace_chunks(doc_id, records)
    return doc_a, doc_b, doc_pending, chunks


def test_vector_search_ranks_similar_chunks_and_reports_score_semantics() -> None:
    settings = _settings()
    provider = RecordingEmbeddingProvider()
    repo = InMemoryRepository()
    doc_a, doc_b, _pending, chunks = _seed(repo, provider)
    provider.calls.clear()
    service = RetrievalService(settings=settings, embedding_provider=provider)

    outcome = service.search(repo, "  pgvector cosine similarity embeddings  ")

    assert outcome.query == "pgvector cosine similarity embeddings"
    assert outcome.strategy == "vector"
    assert outcome.top_k == 3
    assert outcome.embedding_model == "fake-hash-v1"
    assert outcome.embedding_dimension == DIM
    assert outcome.latency_ms >= 0
    assert provider.calls == [["pgvector cosine similarity embeddings"]]

    hits = outcome.results
    assert 1 <= len(hits) <= 3
    top = hits[0]
    assert top.chunk.id == chunks[doc_a.id][0].id
    assert top.retrieval_source == "vector"
    assert top.document_id == doc_a.id
    assert top.document_filename == "vectors.txt"
    assert top.document_metadata == {"category": "core"}
    assert top.distance is not None
    assert top.score == pytest.approx(1.0 - top.distance)
    assert -1.0 <= top.score <= 1.0
    scores = [hit.score for hit in hits]
    assert scores == sorted(scores, reverse=True)
    # Non-indexed documents must never be returned.
    assert all(hit.document_filename != "pending.txt" for hit in hits)
    assert all(hit.document_id in {doc_a.id, doc_b.id} for hit in hits)


def test_filters_top_k_and_min_similarity_are_applied() -> None:
    settings = _settings()
    provider = RecordingEmbeddingProvider()
    repo = InMemoryRepository()
    doc_a, doc_b, _pending, chunks = _seed(repo, provider)
    service = RetrievalService(settings=settings, embedding_provider=provider)

    by_doc = service.search(
        repo, "pgvector cosine similarity", filters=RetrievalFilters(document_ids=[doc_b.id])
    )
    assert [hit.document_id for hit in by_doc.results] == [doc_b.id]

    by_name = service.search(
        repo, "pgvector cosine similarity", filters=RetrievalFilters(filenames=["vectors.txt"])
    )
    assert {hit.chunk.id for hit in by_name.results} <= {chunk.id for chunk in chunks[doc_a.id]}
    assert all(hit.document_filename == "vectors.txt" for hit in by_name.results)

    by_meta = service.search(
        repo,
        "hybrid search lexical vector",
        filters=RetrievalFilters(metadata={"page": 2}),
    )
    assert [hit.chunk.id for hit in by_meta.results] == [chunks[doc_a.id][1].id]

    limited = service.search(repo, "search retrieval embeddings", top_k=1)
    assert len(limited.results) == 1
    assert limited.top_k == 1

    strict = service.search(repo, "banana bread recipe cinnamon", min_similarity=0.8, top_k=10)
    assert strict.min_similarity == 0.8
    assert strict.results
    assert all(hit.score >= 0.8 for hit in strict.results)
    assert all(hit.document_id == doc_b.id for hit in strict.results)

    impossible = service.search(repo, "banana bread", min_similarity=1.0)
    assert all(hit.score == pytest.approx(1.0) for hit in impossible.results)


def test_models_with_incompatible_identity_are_never_mixed() -> None:
    settings = _settings()
    provider = RecordingEmbeddingProvider()
    repo = InMemoryRepository()
    doc_a, _doc_b, _pending, _chunks = _seed(repo, provider)
    # Replace chunks with vectors recorded under a different embedding model.
    chunks = repo.list_chunks(doc_a.id)
    for chunk in chunks:
        chunk.embedding_model = "other-model-v2"
    repo.replace_chunks(doc_a.id, chunks)
    service = RetrievalService(settings=settings, embedding_provider=provider)
    outcome = service.search(
        repo, "pgvector cosine similarity", filters=RetrievalFilters(filenames=["vectors.txt"])
    )
    assert outcome.results == []


def test_default_min_similarity_comes_from_settings_and_can_be_overridden() -> None:
    settings = _settings(retrieval_min_similarity=0.9)
    provider = RecordingEmbeddingProvider()
    repo = InMemoryRepository()
    doc_b, _doc_c, _pending, chunks = _seed(repo, provider)
    service = RetrievalService(settings=settings, embedding_provider=provider)

    default_outcome = service.search(repo, "banana bread recipe cinnamon")
    assert default_outcome.min_similarity == 0.9
    assert all(hit.score >= 0.9 for hit in default_outcome.results)

    explicit_none = service.search(
        repo, "banana bread recipe cinnamon", min_similarity=None, top_k=10
    )
    assert explicit_none.min_similarity is None
    assert len(explicit_none.results) > len(default_outcome.results)


def test_invalid_inputs_raise_safe_validation_errors() -> None:
    settings = _settings()
    provider = RecordingEmbeddingProvider()
    service = RetrievalService(settings=settings, embedding_provider=provider)
    repo = InMemoryRepository()

    for bad_query in ("", "   \n\t ", "valid\x00query", "valid\x07query", "q" * 2001):
        with pytest.raises(AppValidationError):
            service.search(repo, bad_query)
    with pytest.raises(AppValidationError):
        service.search(repo, "valid", top_k=0)
    with pytest.raises(AppValidationError):
        service.search(repo, "valid", top_k=11)
    with pytest.raises(AppValidationError):
        service.search(repo, "valid", top_k=True)
    with pytest.raises(AppValidationError):
        service.search(repo, "valid", top_k=1.5)  # type: ignore[arg-type]
    with pytest.raises(AppValidationError):
        service.search(repo, "valid", min_similarity=1.5)
    with pytest.raises(AppValidationError):
        service.search(repo, "valid", min_similarity=float("nan"))
    with pytest.raises(AppValidationError):
        service.search(repo, "valid", min_similarity=True)
    with pytest.raises(AppValidationError):
        service.search(repo, "valid", strategy="semantic")
    with pytest.raises(AppValidationError):
        service.search(repo, "valid", strategy="")
    with pytest.raises(AppValidationError):
        service.search(repo, "valid", strategy="hybrid", hybrid_candidate_k=0)
    with pytest.raises(AppValidationError):
        service.search(repo, "valid", strategy="hybrid", rrf_k=0)
    with pytest.raises(AppValidationError):
        service.search(repo, "valid", reranker="unknown")
    assert provider.calls == []


def test_provider_dimension_mismatch_and_provider_failure() -> None:
    settings = _settings(embedding_dimension=64)
    provider = RecordingEmbeddingProvider(dimension=DIM)
    service = RetrievalService(settings=settings, embedding_provider=provider)
    with pytest.raises(ProviderError):
        service.search(InMemoryRepository(), "pgvector", strategy="vector")
    assert provider.calls == []

    failing = RecordingEmbeddingProvider(fail=True)
    service = RetrievalService(settings=_settings(), embedding_provider=failing)
    with pytest.raises(ProviderError):
        service.search(InMemoryRepository(), "pgvector")
