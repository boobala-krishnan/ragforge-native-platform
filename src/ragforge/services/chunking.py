"""Service helpers for chunk preview and embeddings connectivity test."""

from __future__ import annotations

import time

from ragforge.core.config import Settings
from ragforge.core.errors import AppValidationError, PayloadTooLargeError, ProviderError
from ragforge.embeddings.base import EmbeddingProvider
from ragforge.ingestion.chunking import (
    TOKENIZER_NAME,
    ChunkConfig,
    RecursiveChunker,
    count_tokens,
)
from ragforge.ingestion.types import ChunkDraft


def preview_chunks(
    *,
    text: str,
    chunk_size: int | None,
    chunk_overlap: int | None,
    strategy: str,
    settings: Settings,
) -> tuple[list[ChunkDraft], ChunkConfig]:
    if not text or not text.strip():
        raise AppValidationError("Text must not be empty")
    if len(text) > settings.max_preview_chars:
        raise PayloadTooLargeError("Preview text exceeds the maximum allowed length")
    config = ChunkConfig(
        strategy=strategy,
        chunk_size=chunk_size if chunk_size is not None else settings.chunk_size,
        chunk_overlap=(chunk_overlap if chunk_overlap is not None else settings.chunk_overlap),
    )
    drafts = RecursiveChunker(config).preview(text)
    if not drafts:
        raise AppValidationError("Text produced no chunks")
    return drafts, config


def test_embedding_provider(provider: EmbeddingProvider, settings: Settings) -> dict[str, object]:
    started = time.perf_counter()
    vectors = provider.embed(["RAGForge embedding connectivity test"])
    provider.validate_vectors(vectors, 1)
    if len(vectors[0]) != settings.embedding_dimension:
        raise ProviderError("Embedding provider dimension does not match configured dimension")
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    return {
        "provider": provider.name,
        "model": provider.model,
        "dimension": len(vectors[0]),
        "sample_token_count": count_tokens("RAGForge embedding connectivity test"),
        "latency_ms": elapsed_ms,
    }


__all__ = ["TOKENIZER_NAME", "preview_chunks", "test_embedding_provider"]
