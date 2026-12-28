"""Embedding provider connectivity test route."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from ragforge.api.deps import get_app_settings
from ragforge.api.schemas.documents import EmbeddingTestResponse
from ragforge.core.config import Settings
from ragforge.services.chunking import test_embedding_provider

router = APIRouter(tags=["embeddings"])


@router.post(
    "/embeddings/test",
    response_model=EmbeddingTestResponse,
    summary="Verify the configured embedding provider",
)
def embeddings_test(
    request: Request,
    settings: Settings = Depends(get_app_settings),
) -> EmbeddingTestResponse:
    provider = request.app.state.embedding_provider
    result = test_embedding_provider(provider, settings)
    return EmbeddingTestResponse(**result)
