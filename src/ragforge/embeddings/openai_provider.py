"""OpenAI-compatible embeddings provider using httpx."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import httpx

from ragforge.core.errors import ProviderConfigurationError, ProviderError, ProviderUnavailableError
from ragforge.core.retry import RetryableCallError, call_with_retries
from ragforge.embeddings.base import EmbeddingProvider


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    name = "openai"

    def __init__(
        self,
        *,
        model: str,
        dimension: int,
        base_url: str,
        api_key: str | None,
        batch_size: int = 64,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key and "api.openai.com" in base_url:
            raise ProviderConfigurationError(
                "RAGFORGE_EMBEDDING_API_KEY is required for the OpenAI embeddings endpoint"
            )
        self.model = model
        self.dimension = dimension
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.batch_size = max(1, batch_size)
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._client = client
        self._sleep = sleep

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _embed_batch(self, client: httpx.Client, batch: list[str]) -> list[list[float]]:
        def _request() -> list[list[float]]:
            try:
                response = client.post(
                    f"{self.base_url}/embeddings",
                    headers=self._headers(),
                    json={"model": self.model, "input": batch},
                    timeout=self.timeout_seconds,
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                raise RetryableCallError("embedding transport error") from exc
            if response.status_code == 429 or response.status_code >= 500:
                retry_after = response.headers.get("retry-after")
                try:
                    parsed = float(retry_after) if retry_after else None
                except ValueError:
                    parsed = None
                raise RetryableCallError("embedding transient error", retry_after=parsed)
            if response.status_code >= 400:
                # Do not echo upstream response bodies (may contain request data).
                raise ProviderError(
                    f"Embedding provider rejected the request (status {response.status_code})"
                )
            try:
                payload = response.json()
                data = sorted(payload["data"], key=lambda item: item.get("index", 0))
                vectors = [list(map(float, item["embedding"])) for item in data]
            except (ValueError, KeyError, TypeError) as exc:
                raise ProviderError("Embedding provider returned a malformed response") from exc
            self.validate_vectors(vectors, len(batch))
            return vectors

        try:
            return call_with_retries(
                _request,
                max_retries=self.max_retries,
                sleep=self._sleep,
            )
        except RetryableCallError as exc:
            raise ProviderUnavailableError(
                "Embedding provider is unavailable after retries"
            ) from exc

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        results: list[list[float]] = []
        owns_client = self._client is None
        client = self._client or httpx.Client()
        try:
            for start in range(0, len(texts), self.batch_size):
                batch = list(texts[start : start + self.batch_size])
                results.extend(self._embed_batch(client, batch))
        finally:
            if owns_client:
                client.close()
        self.validate_vectors(results, len(texts))
        return results
