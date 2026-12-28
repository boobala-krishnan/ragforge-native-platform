from __future__ import annotations

import uuid

import pytest

from ragforge.core.errors import AppValidationError
from ragforge.db.records import ChunkRecord, RetrievedChunk
from ragforge.retrieval.rerank import (
    LexicalOverlapReranker,
    NoopReranker,
    build_reranker,
)


def _hit(content: str, *, score: float = 0.5, document_uuid: uuid.UUID | None = None):
    chunk_id = uuid.uuid4()
    doc_id = document_uuid or uuid.uuid4()
    chunk = ChunkRecord(
        id=chunk_id,
        document_id=doc_id,
        chunk_index=0,
        content=content,
        token_count=len(content.split()),
    )
    return RetrievedChunk(
        chunk=chunk,
        score=score,
        distance=1.0 - score if score <= 1.0 else None,
        document_id=doc_id,
        document_filename="doc.txt",
        retrieval_source="vector",
    )


def test_build_reranker_supports_builtins_and_rejects_unknown() -> None:
    assert build_reranker("none").name == "none"
    assert isinstance(build_reranker("none"), NoopReranker)
    assert build_reranker("lexical").name == "lexical"
    assert isinstance(build_reranker("lexical"), LexicalOverlapReranker)
    with pytest.raises(AppValidationError, match="Unsupported reranker"):
        build_reranker("cross-encoder")


def test_noop_reranker_preserves_order_and_leaves_score_unset() -> None:
    first = _hit("alpha beta", score=0.9)
    second = _hit("gamma delta", score=0.8)
    result = build_reranker("none").rerank("alpha beta", [first, second], top_k=1)
    assert [hit.chunk.id for hit in result] == [first.chunk.id]
    assert result[0].rerank_score is None
    assert result[0].score == 0.9


def test_lexical_reranker_scores_unique_query_token_coverage() -> None:
    first = _hit("alpha beta gamma", score=0.9)
    second = _hit("alpha delta", score=0.8)
    third = _hit("beta gamma", score=0.7)
    reranker = build_reranker("lexical")

    result = reranker.rerank("alpha alpha beta", [first, second, third], top_k=2)

    assert [hit.chunk.id for hit in result] == [first.chunk.id, second.chunk.id]
    assert [hit.rerank_score for hit in result] == [1.0, 0.5]
    # Base retrieval scores are preserved; only ordering/rerank_score change.
    assert [hit.score for hit in result] == [0.9, 0.8]
    assert result[0].retrieval_source == "vector"

    # Equal coverage ties preserve the incoming retrieval order.
    tied = reranker.rerank("alpha beta", [second, third], top_k=2)
    assert [hit.chunk.id for hit in tied] == [second.chunk.id, third.chunk.id]
    assert [hit.rerank_score for hit in tied] == [0.5, 0.5]


def test_lexical_reranker_handles_punctuation_only_query_and_case() -> None:
    first = _hit("ALPHA beta", score=0.4)
    second = _hit("beta gamma", score=0.6)
    reranker = build_reranker("lexical")
    no_tokens = reranker.rerank("???", [first, second], top_k=2)
    assert [hit.chunk.id for hit in no_tokens] == [first.chunk.id, second.chunk.id]
    assert [hit.rerank_score for hit in no_tokens] == [0.0, 0.0]

    case_folded = reranker.rerank("alpha", [second, first], top_k=2)
    assert [hit.chunk.id for hit in case_folded] == [first.chunk.id, second.chunk.id]
    assert [hit.rerank_score for hit in case_folded] == [1.0, 0.0]


def test_lexical_reranker_supports_unicode_letters() -> None:
    exact = _hit("café 量子 αβγ", score=0.4)
    ascii_only = _hit("cafe alpha beta", score=0.9)
    reranker = build_reranker("lexical")
    result = reranker.rerank("CAFÉ 量子", [ascii_only, exact], top_k=2)
    assert [hit.chunk.id for hit in result] == [exact.chunk.id, ascii_only.chunk.id]
    assert [hit.rerank_score for hit in result] == [1.0, 0.0]
