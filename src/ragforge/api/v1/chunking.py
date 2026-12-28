"""Chunk preview route."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ragforge.api.deps import get_app_settings
from ragforge.api.schemas.documents import (
    ChunkingPreviewRequest,
    ChunkingPreviewResponse,
    PreviewChunk,
)
from ragforge.core.config import Settings
from ragforge.ingestion.chunking import TOKENIZER_NAME
from ragforge.services.chunking import preview_chunks

router = APIRouter(tags=["chunking"])


@router.post(
    "/chunking/preview",
    response_model=ChunkingPreviewResponse,
    summary="Preview chunk boundaries and parameters",
)
def chunking_preview(
    body: ChunkingPreviewRequest,
    settings: Settings = Depends(get_app_settings),
) -> ChunkingPreviewResponse:
    drafts, config = preview_chunks(
        text=body.text,
        chunk_size=body.chunk_size,
        chunk_overlap=body.chunk_overlap,
        strategy=body.strategy,
        settings=settings,
    )
    return ChunkingPreviewResponse(
        strategy=config.strategy,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        tokenizer=TOKENIZER_NAME,
        total_chunks=len(drafts),
        total_tokens=sum(draft.token_count for draft in drafts),
        chunks=[
            PreviewChunk(
                index=draft.index,
                content=draft.content,
                token_count=draft.token_count,
                metadata=draft.metadata,
            )
            for draft in drafts
        ],
    )
