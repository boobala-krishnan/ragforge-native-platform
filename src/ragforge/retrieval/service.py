"""Retrieval service: query embedding, database search, fusion, and reranking.

Score semantics (reported per result via ``retrieval_source``/``score_type``):

- ``vector``: ``score`` is cosine similarity ``1 - cosine_distance`` in [-1, 1];
  ``distance`` is the raw cosine distance.
- ``lexical``: PostgreSQL full-text ``ts_rank_cd`` (not comparable to cosine).
- ``hybrid``: ``score`` is Reciprocal Rank Fusion
  ``sum(1 / (rrf_k + rank))`` over the vector and lexical candidate lists
  (1-based ranks), always positive and NOT comparable to cosine similarity.
  ``rrf_score`` semantics apply. Vector candidates honor ``min_similarity``;
  lexical candidates do not (their rank is not a similarity).
- Reranking (``none`` or ``lexical``) reorders candidates and sets
  ``rerank_score`` (0..1 query-token coverage for ``lexical``) without
  changing the base ``score`` semantics.
"""

from __future__ import annotations

import math
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from ragforge.core.config import Settings
from ragforge.core.errors import AppValidationError, ProviderError
from ragforge.db.records import RetrievedChunk
from ragforge.db.repository import Repository, RetrievalFilters
from ragforge.embeddings.base import EmbeddingProvider
from ragforge.retrieval.rerank import Reranker, build_reranker

MAX_QUERY_CHARS = 2_000
MAX_CANDIDATE_K = 200
MAX_RRF_K = 1000
SCORE_TYPES: dict[str, str] = {
    "vector": "cosine_similarity",
    "lexical": "lexical_ts_rank_cd",
    "hybrid": "rrf_score",
}


def score_type_for(retrieval_source: str) -> str:
    """Human/API-readable score semantics for a retrieval source."""
    return SCORE_TYPES.get(retrieval_source, "unknown")


def _validated_rrf_k(rrf_k: int) -> int:
    if not isinstance(rrf_k, int) or isinstance(rrf_k, bool) or not (1 <= rrf_k <= MAX_RRF_K):
        raise AppValidationError(f"rrf_k must be between 1 and {MAX_RRF_K}")
    return rrf_k


def reciprocal_rank_fusion(
    vector_hits: Sequence[RetrievedChunk],
    lexical_hits: Sequence[RetrievedChunk],
    *,
    rrf_k: int,
) -> list[RetrievedChunk]:
    """Fuse ranked vector and lexical hits with Reciprocal Rank Fusion.

    Ranks are 1-based within each leg. Duplicate chunk IDs within a leg keep
    their first (best) rank. Ties are broken by best single-leg rank, then
    chunk ID, so ordering is deterministic. ``rrf_k`` must be an integer in
    ``1..MAX_RRF_K``. The fused hit keeps the vector hit's ``distance`` when
    present (``None`` for lexical-only candidates); its ``retrieval_source``
    is ``"hybrid"`` and ``score`` is the RRF score.
    """
    rrf_k = _validated_rrf_k(rrf_k)
    entries: dict[uuid.UUID, dict[str, Any]] = {}
    for source, hits in (("vector", vector_hits), ("lexical", lexical_hits)):
        seen: set[uuid.UUID] = set()
        for rank, hit in enumerate(hits, start=1):
            chunk_id = hit.chunk.id
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            entry = entries.get(chunk_id)
            if entry is None:
                entry = {
                    "hit": hit,
                    "score": 0.0,
                    "best_rank": rank,
                    "vector_distance": None,
                }
                entries[chunk_id] = entry
            entry["score"] += 1.0 / (rrf_k + rank)
            entry["best_rank"] = min(entry["best_rank"], rank)
            if source == "vector":
                entry["hit"] = hit
                entry["vector_distance"] = hit.distance
    ranked = [
        (entry["score"], entry["best_rank"], str(chunk_id), entry)
        for chunk_id, entry in entries.items()
    ]
    ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
    fused: list[RetrievedChunk] = []
    for score, _best_rank, _chunk_id, entry in ranked:
        base: RetrievedChunk = entry["hit"]
        fused.append(
            replace(
                base,
                score=score,
                distance=entry["vector_distance"],
                retrieval_source="hybrid",
                rerank_score=None,
            )
        )
    return fused


@dataclass(frozen=True, slots=True)
class RetrievalOutcome:
    query: str
    strategy: str
    top_k: int
    results: list[RetrievedChunk]
    embedding_model: str
    embedding_dimension: int
    min_similarity: float | None
    latency_ms: float
    reranker: str = "none"
    rerank_candidate_k: int = 20
    hybrid_candidate_k: int | None = None
    rrf_k: int | None = None


class _Unset:
    pass


UNSET = _Unset()


class RetrievalService:
    """Embeds queries and retrieves chunks through the repository contract.

    Vector ``score`` is cosine similarity (``1 - cosine_distance``) in [-1, 1].
    Both the vector and lexical legs are restricted to indexed chunks recorded
    with the configured provider's model name and dimension inside the database
    query, so incompatible embedding models/dimensions are never mixed into
    results. Hybrid retrieval combines vector and lexical candidates with
    Reciprocal Rank Fusion (``rrf_score``) over a candidate pool of
    ``max(top_k, hybrid_candidate_k, rerank_candidate_k when reranking)``;
    optional reranking reorders that pool and records ``rerank_score``.
    """

    def __init__(self, *, settings: Settings, embedding_provider: EmbeddingProvider) -> None:
        self.settings = settings
        self.embedding_provider = embedding_provider

    def validate_query(self, query: str) -> str:
        cleaned = query.strip()
        if not cleaned:
            raise AppValidationError("Query must not be empty")
        if len(cleaned) > MAX_QUERY_CHARS:
            raise AppValidationError(f"Query must not exceed {MAX_QUERY_CHARS} characters")
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
            raise AppValidationError("Query must not contain control characters")
        return cleaned

    def resolve_top_k(self, top_k: int | None) -> int:
        resolved = self.settings.retrieval_top_k if top_k is None else top_k
        if (
            not isinstance(resolved, int)
            or isinstance(resolved, bool)
            or not (1 <= resolved <= self.settings.retrieval_max_top_k)
        ):
            raise AppValidationError(
                f"top_k must be between 1 and {self.settings.retrieval_max_top_k}"
            )
        return resolved

    def resolve_min_similarity(self, min_similarity: float | None | _Unset) -> float | None:
        if isinstance(min_similarity, _Unset):
            return self.settings.retrieval_min_similarity
        if min_similarity is None:
            return None
        if (
            not isinstance(min_similarity, int | float)
            or isinstance(min_similarity, bool)
            or not math.isfinite(min_similarity)
            or not (-1.0 <= min_similarity <= 1.0)
        ):
            raise AppValidationError("min_similarity must be between -1 and 1")
        return float(min_similarity)

    def resolve_hybrid_candidate_k(self, candidate_k: int | None) -> int:
        resolved = self.settings.hybrid_candidate_k if candidate_k is None else candidate_k
        if (
            not isinstance(resolved, int)
            or isinstance(resolved, bool)
            or not (1 <= resolved <= MAX_CANDIDATE_K)
        ):
            raise AppValidationError(f"hybrid_candidate_k must be between 1 and {MAX_CANDIDATE_K}")
        return resolved

    def resolve_rrf_k(self, rrf_k: int | None) -> int:
        resolved = self.settings.rrf_k if rrf_k is None else rrf_k
        return _validated_rrf_k(resolved)

    def resolve_reranker(self, reranker: str | None) -> Reranker:
        resolved = self.settings.retrieval_reranker if reranker is None else reranker
        return build_reranker(resolved)

    def _embed_query(self, query: str) -> list[float]:
        if self.embedding_provider.dimension != self.settings.embedding_dimension:
            raise ProviderError(
                "Embedding provider dimension does not match configured vector dimension"
            )
        vectors = self.embedding_provider.embed([query])
        self.embedding_provider.validate_vectors(vectors, 1)
        embedding = vectors[0]
        if len(embedding) != self.settings.embedding_dimension:
            raise ProviderError("Embedding dimension does not match configured vector dimension")
        return embedding

    def _vector_search(
        self,
        repo: Repository,
        query: str,
        *,
        top_k: int,
        filters: RetrievalFilters | None,
        min_similarity: float | None,
    ) -> list[RetrievedChunk]:
        embedding = self._embed_query(query)
        return repo.vector_search(
            embedding,
            embedding_model=self.embedding_provider.model,
            embedding_dimension=self.embedding_provider.dimension,
            top_k=top_k,
            filters=filters,
            min_similarity=min_similarity,
        )

    def search(
        self,
        repo: Repository,
        query: str,
        *,
        top_k: int | None = None,
        filters: RetrievalFilters | None = None,
        strategy: str | None = None,
        min_similarity: float | None | _Unset = UNSET,
        hybrid_candidate_k: int | None = None,
        rrf_k: int | None = None,
        reranker: str | None = None,
    ) -> RetrievalOutcome:
        """Retrieve chunks relevant to ``query`` without calling an LLM."""
        cleaned_query = self.validate_query(query)
        resolved_top_k = self.resolve_top_k(top_k)
        resolved_strategy = self.settings.retrieval_strategy if strategy is None else strategy
        if not isinstance(resolved_strategy, str) or resolved_strategy not in (
            "vector",
            "hybrid",
        ):
            raise AppValidationError(f"Unsupported retrieval strategy: {resolved_strategy}")
        effective_min_similarity = self.resolve_min_similarity(min_similarity)
        resolved_hybrid_candidate_k = self.resolve_hybrid_candidate_k(hybrid_candidate_k)
        resolved_rrf_k = self.resolve_rrf_k(rrf_k)
        reranker_impl = self.resolve_reranker(reranker)
        started = time.perf_counter()
        if resolved_strategy == "hybrid":
            vector_top_k = max(
                resolved_top_k,
                resolved_hybrid_candidate_k,
                self.settings.rerank_candidate_k if reranker_impl.name != "none" else 0,
            )
            results = self._hybrid_search(
                repo,
                cleaned_query,
                top_k=resolved_top_k,
                filters=filters,
                min_similarity=effective_min_similarity,
                candidate_k=vector_top_k,
                rrf_k=resolved_rrf_k,
                reranker=reranker_impl,
            )
            hybrid_candidate_out: int | None = resolved_hybrid_candidate_k
            rrf_k_out: int | None = resolved_rrf_k
        else:
            fetch_k = (
                max(resolved_top_k, self.settings.rerank_candidate_k)
                if reranker_impl.name != "none"
                else resolved_top_k
            )
            hits = self._vector_search(
                repo,
                cleaned_query,
                top_k=fetch_k,
                filters=filters,
                min_similarity=effective_min_similarity,
            )
            results = reranker_impl.rerank(cleaned_query, hits, top_k=resolved_top_k)
            hybrid_candidate_out = None
            rrf_k_out = None
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        return RetrievalOutcome(
            query=cleaned_query,
            strategy=resolved_strategy,
            top_k=resolved_top_k,
            results=results,
            embedding_model=self.embedding_provider.model,
            embedding_dimension=self.embedding_provider.dimension,
            min_similarity=effective_min_similarity,
            latency_ms=elapsed_ms,
            reranker=reranker_impl.name,
            rerank_candidate_k=self.settings.rerank_candidate_k,
            hybrid_candidate_k=hybrid_candidate_out,
            rrf_k=rrf_k_out,
        )

    def _hybrid_search(
        self,
        repo: Repository,
        query: str,
        *,
        top_k: int,
        filters: RetrievalFilters | None,
        min_similarity: float | None,
        candidate_k: int,
        rrf_k: int,
        reranker: Reranker,
    ) -> list[RetrievedChunk]:
        embedding = self._embed_query(query)
        vector_hits = repo.vector_search(
            embedding,
            embedding_model=self.embedding_provider.model,
            embedding_dimension=self.embedding_provider.dimension,
            top_k=candidate_k,
            filters=filters,
            min_similarity=min_similarity,
        )
        lexical_hits = repo.lexical_search(
            query,
            embedding_model=self.embedding_provider.model,
            embedding_dimension=self.embedding_provider.dimension,
            top_k=candidate_k,
            filters=filters,
        )
        fused = reciprocal_rank_fusion(vector_hits, lexical_hits, rrf_k=rrf_k)
        if reranker.name != "none":
            return reranker.rerank(query, fused[:candidate_k], top_k=top_k)
        return fused[:top_k]

    def embedding_identity(self) -> dict[str, Any]:
        return {
            "embedding_provider": self.embedding_provider.name,
            "embedding_model": self.embedding_provider.model,
            "embedding_dimension": self.embedding_provider.dimension,
        }
