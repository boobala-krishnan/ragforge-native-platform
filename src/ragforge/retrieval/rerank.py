"""Deterministic reranking interface and built-in implementations.

Rerankers reorder already-retrieved candidates and return at most ``top_k``
hits. They never change the base retrieval ``score`` semantics; the reranker's
own score is stored in ``RetrievedChunk.rerank_score``.

Built-ins:

- ``none``: no reranking, preserve retrieval order.
- ``lexical``: deterministic query-token coverage over chunk content
  (Unicode-aware lowercased alphanumeric runs, unique query tokens). The score
  is ``|query_tokens & chunk_tokens| / |query_tokens|`` in [0, 1]; ties preserve
  the incoming retrieval order. It is a local heuristic, not a semantic
  cross-encoder.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol, runtime_checkable

from ragforge.core.errors import AppValidationError
from ragforge.db.records import RetrievedChunk

RERANKER_NAMES: tuple[str, ...] = ("none", "lexical")


def _tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    current: list[str] = []
    for char in text.casefold():
        if char.isalnum():
            current.append(char)
        elif current:
            tokens.add("".join(current))
            current.clear()
    if current:
        tokens.add("".join(current))
    return tokens


@runtime_checkable
class Reranker(Protocol):
    """Interface for reranking retrieved candidates."""

    name: str

    def rerank(
        self, query: str, hits: Sequence[RetrievedChunk], *, top_k: int
    ) -> list[RetrievedChunk]: ...


class NoopReranker:
    """Preserve retrieval order; no rerank score is attached."""

    name = "none"

    def rerank(
        self, query: str, hits: Sequence[RetrievedChunk], *, top_k: int
    ) -> list[RetrievedChunk]:
        del query
        return list(hits[:top_k])


class LexicalOverlapReranker:
    """Deterministic query-token coverage reranker (local heuristic)."""

    name = "lexical"

    def rerank(
        self, query: str, hits: Sequence[RetrievedChunk], *, top_k: int
    ) -> list[RetrievedChunk]:
        query_tokens = _tokens(query)
        scored: list[tuple[float, int, RetrievedChunk]] = []
        for index, hit in enumerate(hits):
            if query_tokens:
                coverage = round(
                    len(query_tokens & _tokens(hit.chunk.content)) / len(query_tokens), 6
                )
            else:
                coverage = 0.0
            scored.append((coverage, index, hit))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [replace(hit, rerank_score=coverage) for coverage, _index, hit in scored[:top_k]]


_RERANKERS: dict[str, type[NoopReranker] | type[LexicalOverlapReranker]] = {
    "none": NoopReranker,
    "lexical": LexicalOverlapReranker,
}


def build_reranker(name: str) -> Reranker:
    """Return a reranker implementation for a validated configuration name."""
    factory = _RERANKERS.get(name) if isinstance(name, str) else None
    if factory is None:
        raise AppValidationError(
            f"Unsupported reranker: {name}; expected one of {', '.join(RERANKER_NAMES)}"
        )
    return factory()
