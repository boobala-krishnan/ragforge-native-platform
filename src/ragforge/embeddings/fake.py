"""Deterministic offline embedding provider for tests and local development.

Uses signed feature hashing over word tokens so texts sharing vocabulary have
higher cosine similarity. It is NOT a semantic model and must not be used for
production retrieval quality claims.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence

from ragforge.embeddings.base import EmbeddingProvider

_WORD_RE = re.compile(r"[a-z0-9]+")


class FakeEmbeddingProvider(EmbeddingProvider):
    name = "fake"

    def __init__(self, *, model: str = "fake-hash-v1", dimension: int = 1536) -> None:
        if dimension < 1:
            raise ValueError("dimension must be positive")
        self.model = model
        self.dimension = dimension

    def _token_vector(self, token: str) -> tuple[int, float]:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:8], "big") % self.dimension
        sign = 1.0 if digest[8] & 1 else -1.0
        return index, sign

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dimension
            tokens = _WORD_RE.findall(text.lower())
            if not tokens:
                digest = hashlib.sha256(text.encode("utf-8")).digest()
                index = int.from_bytes(digest[:8], "big") % self.dimension
                vector[index] = 1.0
            else:
                for token in tokens:
                    index, sign = self._token_vector(token)
                    vector[index] += sign
            norm = math.sqrt(sum(value * value for value in vector))
            if norm == 0.0:
                vector[0] = 1.0
                norm = 1.0
            vectors.append([value / norm for value in vector])
        self.validate_vectors(vectors, len(texts))
        return vectors
