from __future__ import annotations

import json

import httpx
import pytest

from ragforge.core.config import Settings
from ragforge.core.errors import (
    AppValidationError,
    ProviderConfigurationError,
    ProviderError,
    ProviderUnavailableError,
)
from ragforge.core.storage import LocalStorage
from ragforge.embeddings.factory import build_embedding_provider
from ragforge.embeddings.fake import FakeEmbeddingProvider
from ragforge.embeddings.openai_provider import OpenAICompatibleEmbeddingProvider
from tests.conftest import make_settings


def test_fake_embeddings_are_deterministic_normalized_and_semantic_proxy() -> None:
    provider = FakeEmbeddingProvider(dimension=32)
    vectors = provider.embed(["retrieval augmented generation", "retrieval augmented generation"])
    assert vectors[0] == vectors[1]
    assert len(vectors[0]) == 32
    assert sum(v * v for v in vectors[0]) == pytest.approx(1.0)
    related = provider.embed(["retrieval augmented search"])
    unrelated = provider.embed(["banana smoothie recipe"])
    dot_related = sum(a * b for a, b in zip(vectors[0], related[0], strict=True))
    dot_unrelated = sum(a * b for a, b in zip(vectors[0], unrelated[0], strict=True))
    assert dot_related > dot_unrelated


def test_factory_builds_fake_and_rejects_keyless_openai() -> None:
    provider = build_embedding_provider(make_settings())
    assert isinstance(provider, FakeEmbeddingProvider)
    with pytest.raises(ProviderConfigurationError):
        build_embedding_provider(
            make_settings(
                embedding_provider="openai",
                embedding_base_url="https://api.openai.com/v1",
            )
        )


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_openai_provider_batches_sorts_and_validates() -> None:
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        calls.append(payload)
        assert request.headers["authorization"] == "Bearer test-key"
        inputs = payload["input"]
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [float(i + 1), 0.0, 0.0]}
                    for i in reversed(range(len(inputs)))
                ]
            },
        )

    provider = OpenAICompatibleEmbeddingProvider(
        model="text-embedding-test",
        dimension=3,
        base_url="https://example.test/v1",
        api_key="test-key",
        batch_size=2,
        client=_client(handler),
    )
    vectors = provider.embed(["a", "b", "c"])
    assert calls[0]["input"] == ["a", "b"]
    assert calls[1]["input"] == ["c"]
    # Sorted by index: first batch [1.0,0,0], [2.0,0,0]; second [1.0,0,0]
    assert vectors == [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    assert provider.embed([]) == []


def test_openai_provider_retries_429_and_5xx_then_succeeds() -> None:
    attempts: list[int] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) == 1:
            return httpx.Response(429, headers={"Retry-After": "0.01"})
        if len(attempts) == 2:
            return httpx.Response(503)
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]})

    provider = OpenAICompatibleEmbeddingProvider(
        model="m",
        dimension=2,
        base_url="https://example.test/v1",
        api_key="k",
        max_retries=3,
        client=_client(handler),
        sleep=sleeps.append,
    )
    assert provider.embed(["hello"]) == [[1.0, 0.0]]
    assert len(attempts) == 3
    assert sleeps[0] == pytest.approx(0.01)
    assert sleeps[1] >= 0


def test_openai_provider_does_not_retry_client_errors() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(400, json={"error": {"message": "bad key sk-leakme12345"}})

    provider = OpenAICompatibleEmbeddingProvider(
        model="m",
        dimension=2,
        base_url="https://example.test/v1",
        api_key="sk-secret-value",
        max_retries=3,
        client=_client(handler),
    )
    with pytest.raises(ProviderError) as exc_info:
        provider.embed(["hello"])
    assert len(calls) == 1
    assert "sk-secret-value" not in str(exc_info.value)


def test_openai_provider_timeouts_exhaust_retries_and_dimension_mismatch() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout")

    provider = OpenAICompatibleEmbeddingProvider(
        model="m",
        dimension=2,
        base_url="https://example.test/v1",
        api_key="k",
        max_retries=1,
        client=_client(timeout_handler),
        sleep=lambda _: None,
    )
    with pytest.raises(ProviderUnavailableError):
        provider.embed(["hello"])

    def wrong_dim(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})

    bad = OpenAICompatibleEmbeddingProvider(
        model="m",
        dimension=2,
        base_url="https://example.test/v1",
        api_key="k",
        client=_client(wrong_dim),
    )
    with pytest.raises(ProviderError, match="dimension mismatch"):
        bad.embed(["hello"])


def test_local_storage_generates_safe_keys_and_blocks_traversal(tmp_path) -> None:
    storage = LocalStorage(tmp_path)
    key = storage.save(b"hello", ".txt")
    assert key.endswith(".txt") and len(key.split(".")[0]) == 32
    assert storage.read(key) == b"hello"
    assert storage.exists(key)
    assert not (tmp_path.parent / "outside.txt").exists()
    with pytest.raises(AppValidationError):
        storage.read("../outside.txt")
    with pytest.raises(AppValidationError):
        storage.read("not-a-valid-key.txt")
    storage.delete(key)
    assert not storage.exists(key)
    with pytest.raises(AppValidationError):
        storage.save(b"x", "../exe")


def test_embeddings_factory_uses_effective_model(monkeypatch) -> None:
    settings = Settings(
        _env_file=None,
        embedding_provider="fake",
        embedding_model="custom-model",
        embedding_dimension=16,
    )
    provider = build_embedding_provider(settings)
    assert provider.model == "custom-model" and provider.dimension == 16
