from __future__ import annotations

import dataclasses
import uuid
from typing import Any

import pytest

from ragforge.core.errors import AppValidationError
from ragforge.db.memory_repository import InMemoryRepository
from ragforge.db.records import ChunkRecord, DocumentRecord, RetrievedChunk
from ragforge.db.repository import RetrievalFilters
from ragforge.embeddings.base import EmbeddingProvider
from ragforge.embeddings.fake import FakeEmbeddingProvider
from ragforge.retrieval.service import RetrievalService, reciprocal_rank_fusion
from tests.conftest import make_settings

DIM = 32


class FakeEmbedding(EmbeddingProvider):
    name = "fake"
    model = "fake-hash-v1"

    def __init__(self, dimension: int = DIM) -> None:
        self.dimension = dimension
        self.calls: list[list[str]] = []
        self._inner = FakeEmbeddingProvider(dimension=dimension, model="fake-hash-v1")

    def embed(self, texts):
        self.calls.append(list(texts))
        return self._inner.embed(texts)


class StubSearchRepository:
    def __init__(
        self, vector_hits: list[RetrievedChunk], lexical_hits: list[RetrievedChunk]
    ) -> None:
        self.vector_hits = vector_hits
        self.lexical_hits = lexical_hits
        self.vector_calls: list[dict[str, Any]] = []
        self.lexical_calls: list[dict[str, Any]] = []

    def vector_search(
        self,
        embedding,
        *,
        embedding_model,
        embedding_dimension,
        top_k,
        filters=None,
        min_similarity=None,
    ):
        self.vector_calls.append(
            {
                "embedding": list(embedding),
                "embedding_model": embedding_model,
                "embedding_dimension": embedding_dimension,
                "top_k": top_k,
                "filters": filters,
                "min_similarity": min_similarity,
            }
        )
        return list(self.vector_hits[:top_k])

    def lexical_search(
        self,
        query,
        *,
        embedding_model,
        embedding_dimension,
        top_k,
        filters=None,
    ):
        self.lexical_calls.append(
            {
                "query": query,
                "embedding_model": embedding_model,
                "embedding_dimension": embedding_dimension,
                "top_k": top_k,
                "filters": filters,
            }
        )
        return list(self.lexical_hits[:top_k])


def _hit(
    content: str,
    *,
    score: float,
    distance: float | None = None,
    source: str = "vector",
    chunk_id: uuid.UUID | None = None,
) -> RetrievedChunk:
    cid = chunk_id or uuid.uuid4()
    doc_id = uuid.uuid4()
    chunk = ChunkRecord(
        id=cid,
        document_id=doc_id,
        chunk_index=0,
        content=content,
        token_count=len(content.split()),
    )
    return RetrievedChunk(
        chunk=chunk,
        score=score,
        distance=distance,
        document_id=doc_id,
        document_filename=f"{cid.hex[:8]}.txt",
        retrieval_source=source,
    )


def _settings(**overrides):
    defaults = {
        "embedding_dimension": DIM,
        "retrieval_top_k": 3,
        "retrieval_max_top_k": 10,
        "hybrid_candidate_k": 20,
        "rrf_k": 60,
        "rerank_candidate_k": 20,
        "retrieval_reranker": "none",
    }
    defaults.update(overrides)
    return make_settings(**defaults)


def test_reciprocal_rank_fusion_formula_order_and_metadata() -> None:
    vector = [
        _hit("vector top", score=0.9, distance=0.1),
        _hit("shared", score=0.8, distance=0.2),
    ]
    lexical = [
        _hit("shared", score=5.0, source="lexical"),
        _hit("lexical only", score=3.0, source="lexical"),
    ]
    shared_id = vector[1].chunk.id
    lexical[0] = RetrievedChunk(
        chunk=vector[1].chunk,
        score=5.0,
        document_id=vector[1].document_id,
        document_filename=vector[1].document_filename,
        retrieval_source="lexical",
    )

    fused = reciprocal_rank_fusion(vector, lexical, rrf_k=60)

    assert [hit.chunk.id for hit in fused] == [
        shared_id,
        vector[0].chunk.id,
        lexical[1].chunk.id,
    ]
    assert all(hit.retrieval_source == "hybrid" for hit in fused)
    assert all(hit.rerank_score is None for hit in fused)
    assert fused[0].score == pytest.approx(1.0 / 62 + 1.0 / 61)
    assert fused[1].score == pytest.approx(1.0 / 61)
    assert fused[2].score == pytest.approx(1.0 / 62)
    assert fused[0].distance == pytest.approx(0.2)
    assert fused[1].distance == pytest.approx(0.1)
    assert fused[2].distance is None
    assert [hit.score for hit in fused] == sorted((hit.score for hit in fused), reverse=True)


def test_reciprocal_rank_fusion_tie_break_and_duplicate_rank_handling() -> None:
    first = _hit("first", score=1.0, chunk_id=uuid.UUID(int=1))
    second = _hit("second", score=1.0, chunk_id=uuid.UUID(int=2))
    # Symmetric ranks produce identical RRF scores; best rank also ties, so chunk id orders.
    fused = reciprocal_rank_fusion([first, second], [second, first], rrf_k=60)
    assert [hit.chunk.id for hit in fused] == [first.chunk.id, second.chunk.id]

    # Duplicate chunk IDs within a leg keep their first (best) rank only.
    duplicated = reciprocal_rank_fusion([first, first, second], [], rrf_k=60)
    assert [hit.chunk.id for hit in duplicated] == [first.chunk.id, second.chunk.id]
    assert duplicated[0].score == pytest.approx(1.0 / 61)
    assert duplicated[1].score == pytest.approx(1.0 / 63)


def test_reciprocal_rank_fusion_validates_rrf_k() -> None:
    for bad in (0, -1, -61, 1001, True, 1.5, "60"):
        with pytest.raises(AppValidationError, match="rrf_k"):
            reciprocal_rank_fusion([], [], rrf_k=bad)  # type: ignore[arg-type]


def test_hybrid_search_uses_both_legs_once_with_expected_parameters() -> None:
    provider = FakeEmbedding()
    shared = _hit("shared", score=0.8, distance=0.2)
    vector = [shared, _hit("vector only", score=0.9, distance=0.1)]
    lexical = [
        RetrievedChunk(
            chunk=shared.chunk,
            score=4.0,
            document_id=shared.document_id,
            document_filename=shared.document_filename,
            retrieval_source="lexical",
        ),
        _hit("lexical only", score=3.0, source="lexical"),
    ]
    repo = StubSearchRepository(vector, lexical)
    filters = RetrievalFilters(filenames=["doc.txt"])
    settings = _settings(hybrid_candidate_k=4, rrf_k=30)
    service = RetrievalService(settings=settings, embedding_provider=provider)

    outcome = service.search(
        repo,
        "hybrid query",
        top_k=2,
        strategy="hybrid",
        min_similarity=0.25,
        filters=filters,
        hybrid_candidate_k=5,
        rrf_k=40,
    )

    assert provider.calls == [["hybrid query"]]
    assert len(repo.vector_calls) == 1
    assert len(repo.lexical_calls) == 1
    vector_call = repo.vector_calls[0]
    assert vector_call["top_k"] == 5  # max(top_k=2, hybrid_candidate_k=5)
    assert vector_call["min_similarity"] == 0.25
    assert vector_call["filters"] is filters
    assert vector_call["embedding_model"] == "fake-hash-v1"
    assert vector_call["embedding_dimension"] == DIM
    assert repo.lexical_calls[0] == {
        "query": "hybrid query",
        "embedding_model": "fake-hash-v1",
        "embedding_dimension": DIM,
        "top_k": 5,
        "filters": filters,
    }

    assert outcome.strategy == "hybrid"
    assert outcome.top_k == 2
    assert outcome.reranker == "none"
    assert outcome.hybrid_candidate_k == 5
    assert outcome.rrf_k == 40
    assert outcome.min_similarity == 0.25
    assert len(outcome.results) == 2
    assert outcome.results[0].chunk.id == shared.chunk.id
    assert outcome.results[0].score == pytest.approx(1.0 / 41 + 1.0 / 41)
    assert outcome.results[0].retrieval_source == "hybrid"
    assert outcome.results[0].distance == pytest.approx(0.2)


def test_hybrid_search_with_lexical_reranker_uses_rerank_candidate_pool() -> None:
    provider = FakeEmbedding()
    lexical_best = _hit("nothing relevant", score=0.9, distance=0.1)
    exact_match = _hit("hybrid query terms alpha beta", score=0.5, distance=0.5)
    other = _hit("unrelated content", score=0.4, distance=0.6)
    repo = StubSearchRepository([lexical_best, exact_match, other], [lexical_best, other])
    settings = _settings(hybrid_candidate_k=2, rerank_candidate_k=5)
    service = RetrievalService(settings=settings, embedding_provider=provider)

    outcome = service.search(
        repo,
        "hybrid query terms alpha beta",
        top_k=1,
        strategy="hybrid",
        reranker="lexical",
        min_similarity=None,
    )

    assert repo.vector_calls[0]["top_k"] == 5  # max(top_k=1, hybrid_candidate_k=2, rerank=5)
    assert repo.lexical_calls[0]["top_k"] == 5
    assert outcome.strategy == "hybrid"
    assert outcome.reranker == "lexical"
    assert outcome.rerank_candidate_k == 5
    assert outcome.top_k == 1
    assert outcome.results[0].chunk.id == exact_match.chunk.id
    assert outcome.results[0].rerank_score == 1.0
    assert outcome.results[0].retrieval_source == "hybrid"
    assert outcome.results[0].score == pytest.approx(1.0 / 62)


def test_hybrid_reranker_pool_uses_max_candidate_k_when_candidate_exceeds_rerank_k() -> None:
    provider = FakeEmbedding()
    first = _hit("unrelated one", score=0.9, distance=0.1)
    second = _hit("unrelated two", score=0.8, distance=0.2)
    third = _hit("unrelated three", score=0.7, distance=0.3)
    needle = _hit("needle target", score=0.6, distance=0.4)
    repo = StubSearchRepository([first, second, third, needle], [])
    settings = _settings(hybrid_candidate_k=8, rerank_candidate_k=2)
    service = RetrievalService(settings=settings, embedding_provider=provider)

    outcome = service.search(
        repo,
        "needle",
        top_k=1,
        strategy="hybrid",
        reranker="lexical",
        min_similarity=None,
    )

    # max(top_k=1, hybrid_candidate_k=8, rerank_candidate_k=2) = 8; the pooled
    # candidate at fused rank 4 is still eligible for reranking despite
    # rerank_candidate_k being smaller than hybrid_candidate_k.
    assert repo.vector_calls[0]["top_k"] == 8
    assert repo.lexical_calls[0]["top_k"] == 8
    assert outcome.rerank_candidate_k == 2
    assert outcome.results[0].chunk.id == needle.chunk.id
    assert outcome.results[0].rerank_score == 1.0


def test_vector_search_with_reranker_fetches_pool_and_reorders_only() -> None:
    provider = FakeEmbedding()
    irrelevant = _hit("nothing relevant", score=0.95, distance=0.05)
    relevant = _hit("pineapple pizza recipe", score=0.60, distance=0.40)
    middle = _hit("unrelated filler", score=0.70, distance=0.30)
    repo = StubSearchRepository([irrelevant, middle, relevant], [])
    settings = _settings(rerank_candidate_k=5)
    service = RetrievalService(settings=settings, embedding_provider=provider)

    outcome = service.search(
        repo,
        "pineapple pizza",
        top_k=1,
        strategy="vector",
        reranker="lexical",
        min_similarity=None,
    )

    assert repo.vector_calls[0]["top_k"] == 5  # max(top_k=1, rerank_candidate_k=5)
    assert repo.lexical_calls == []
    assert outcome.strategy == "vector"
    assert outcome.reranker == "lexical"
    assert outcome.hybrid_candidate_k is None
    assert outcome.rrf_k is None
    assert outcome.results[0].chunk.id == relevant.chunk.id
    assert outcome.results[0].rerank_score == 1.0
    assert outcome.results[0].score == 0.60
    assert outcome.results[0].retrieval_source == "vector"


def test_reranker_default_comes_from_settings_and_can_be_overridden() -> None:
    provider = FakeEmbedding()
    relevant = _hit("alpha beta", score=0.4, distance=0.6)
    irrelevant = _hit("gamma delta", score=0.9, distance=0.1)
    repo = StubSearchRepository([irrelevant, relevant], [])
    settings = _settings(retrieval_reranker="lexical", rerank_candidate_k=2)
    service = RetrievalService(settings=settings, embedding_provider=provider)

    default_outcome = service.search(repo, "alpha beta", top_k=1)
    assert default_outcome.reranker == "lexical"
    assert default_outcome.results[0].chunk.id == relevant.chunk.id

    disabled = service.search(repo, "alpha beta", top_k=1, reranker="none")
    assert disabled.reranker == "none"
    assert disabled.results[0].chunk.id == irrelevant.chunk.id
    assert disabled.results[0].rerank_score is None


def test_hybrid_invalid_parameters_are_rejected_before_embedding() -> None:
    provider = FakeEmbedding()
    repo = StubSearchRepository([], [])
    service = RetrievalService(settings=_settings(), embedding_provider=provider)

    for kwargs in (
        {"hybrid_candidate_k": 0},
        {"hybrid_candidate_k": 201},
        {"rrf_k": 0},
        {"rrf_k": 1001},
        {"reranker": "cross-encoder"},
    ):
        with pytest.raises(AppValidationError):
            service.search(repo, "valid", strategy="hybrid", **kwargs)
    assert provider.calls == []
    assert repo.vector_calls == []
    assert repo.lexical_calls == []


def test_hybrid_filter_is_applied_to_both_legs_with_memory_repository() -> None:
    provider = FakeEmbedding()
    settings = _settings(embedding_dimension=32, retrieval_top_k=3, hybrid_candidate_k=5)
    repo = InMemoryRepository()
    doc_a = repo.add_document(
        DocumentRecord(
            id=uuid.uuid4(),
            filename="a.txt",
            content_type="text/plain",
            size_bytes=10,
            checksum_sha256="a" * 64,
            storage_key="a.txt",
            status="indexed",
        )
    )
    doc_b = repo.add_document(
        DocumentRecord(
            id=uuid.uuid4(),
            filename="b.txt",
            content_type="text/plain",
            size_bytes=10,
            checksum_sha256="b" * 64,
            storage_key="b.txt",
            status="indexed",
        )
    )
    contents = [
        (doc_a, "hybrid retrieval combines lexical and vector candidates"),
        (doc_b, "hybrid retrieval banana bread recipe"),
    ]
    vectors = provider.embed([text for _, text in contents])
    for (doc, text), vector in zip(contents, vectors, strict=True):
        repo.replace_chunks(
            doc.id,
            [
                ChunkRecord(
                    id=uuid.uuid4(),
                    document_id=doc.id,
                    chunk_index=0,
                    content=text,
                    token_count=len(text.split()),
                    metadata={"source": doc.filename},
                    embedding=vector,
                    embedding_provider=provider.name,
                    embedding_model=provider.model,
                    embedding_dimension=provider.dimension,
                )
            ],
        )
    service = RetrievalService(settings=settings, embedding_provider=provider)
    outcome = service.search(
        repo,
        "hybrid retrieval lexical vector",
        strategy="hybrid",
        filters=RetrievalFilters(filenames=["a.txt"]),
        top_k=5,
    )
    assert outcome.results
    assert all(hit.document_filename == "a.txt" for hit in outcome.results)
    assert all(hit.retrieval_source == "hybrid" for hit in outcome.results)


def test_hybrid_excludes_chunks_with_incompatible_embedding_identity_from_both_legs() -> None:
    provider = FakeEmbedding()
    settings = _settings(embedding_dimension=32, retrieval_top_k=3, hybrid_candidate_k=5)
    repo = InMemoryRepository()
    doc = repo.add_document(
        DocumentRecord(
            id=uuid.uuid4(),
            filename="stale.txt",
            content_type="text/plain",
            size_bytes=10,
            checksum_sha256="c" * 64,
            storage_key="stale.txt",
            status="indexed",
        )
    )
    text = "hybrid retrieval stale embedding model content"
    vector = provider.embed([text])[0]
    chunk = ChunkRecord(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=0,
        content=text,
        token_count=len(text.split()),
        metadata={"source": "stale.txt"},
        embedding=vector,
        embedding_provider=provider.name,
        embedding_model=provider.model,
        embedding_dimension=provider.dimension,
    )
    repo.replace_chunks(doc.id, [chunk])
    service = RetrievalService(settings=settings, embedding_provider=provider)
    assert service.search(repo, "hybrid retrieval stale", strategy="hybrid").results

    repo.replace_chunks(doc.id, [dataclasses.replace(chunk, embedding_model="other-model")])
    direct_lexical = repo.lexical_search(
        "hybrid retrieval stale",
        embedding_model=provider.model,
        embedding_dimension=provider.dimension,
        top_k=5,
    )
    assert direct_lexical == []
    assert service.search(repo, "hybrid retrieval stale", strategy="hybrid").results == []


def test_memory_lexical_search_tokenizes_unicode_letters() -> None:
    provider = FakeEmbedding()
    repo = InMemoryRepository()
    doc = repo.add_document(
        DocumentRecord(
            id=uuid.uuid4(),
            filename="unicode.txt",
            content_type="text/plain",
            size_bytes=10,
            checksum_sha256="d" * 64,
            storage_key="unicode.txt",
            status="indexed",
        )
    )
    text = "café 量子 αβγ"
    chunk = ChunkRecord(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=0,
        content=text,
        token_count=len(text.split()),
        embedding=provider.embed([text])[0],
        embedding_provider=provider.name,
        embedding_model=provider.model,
        embedding_dimension=provider.dimension,
    )
    repo.replace_chunks(doc.id, [chunk])
    hits = repo.lexical_search(
        "CAFÉ 量子",
        embedding_model=provider.model,
        embedding_dimension=provider.dimension,
        top_k=5,
    )
    assert [hit.chunk.id for hit in hits] == [chunk.id]
    assert hits[0].score == 2.0
