"""Embedding provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from ragforge.core.errors import ProviderError


class EmbeddingProvider(ABC):
    """Provider abstraction for batch embeddings."""

    name: str
    model: str
    dimension: int

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per input text, in input order.

        Implementations must preserve order, respect configured batch sizes,
        handle transient retries, and validate vector dimensions.
        """

    def validate_vectors(self, vectors: list[list[float]], expected_count: int) -> None:
        if len(vectors) != expected_count:
            raise ProviderError("Embedding provider returned an unexpected number of vectors")
        for vector in vectors:
            if len(vector) != self.dimension:
                raise ProviderError(
                    f"Embedding dimension mismatch: expected {self.dimension}, got {len(vector)}"
                )
