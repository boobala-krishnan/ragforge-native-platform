"""Embedding provider factory."""

from __future__ import annotations

from ragforge.core.config import Settings
from ragforge.embeddings.base import EmbeddingProvider
from ragforge.embeddings.fake import FakeEmbeddingProvider
from ragforge.embeddings.openai_provider import OpenAICompatibleEmbeddingProvider


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider == "fake":
        return FakeEmbeddingProvider(
            model=settings.embedding_model_name,
            dimension=settings.embedding_dimension,
        )
    api_key = settings.embedding_api_key.get_secret_value() if settings.embedding_api_key else None
    return OpenAICompatibleEmbeddingProvider(
        model=settings.embedding_model_name,
        dimension=settings.embedding_dimension,
        base_url=settings.embedding_base_url,
        api_key=api_key,
        batch_size=settings.embedding_batch_size,
        timeout_seconds=settings.embedding_timeout_seconds,
        max_retries=settings.embedding_max_retries,
    )
