"""Versioned API router (/api/v1)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ragforge.api.deps import require_api_key
from ragforge.api.v1 import chat, chunking, documents, embeddings, evaluation, retrieval

router = APIRouter(dependencies=[Depends(require_api_key)])
router.include_router(documents.router)
router.include_router(chunking.router)
router.include_router(embeddings.router)
router.include_router(retrieval.router)
router.include_router(chat.router)
router.include_router(evaluation.router)
