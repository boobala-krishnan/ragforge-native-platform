from __future__ import annotations

from fastapi.testclient import TestClient

from tests.conftest import make_settings


def test_chunking_preview_returns_chunks_and_parameters(make_app, settings) -> None:
    client = TestClient(make_app(local_settings=make_settings(storage_dir=settings.storage_dir)))
    text = " ".join(f"Sentence number {i} contains several words." for i in range(20))
    response = client.post(
        "/api/v1/chunking/preview",
        json={"text": text, "chunk_size": 25, "chunk_overlap": 5, "strategy": "recursive"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["strategy"] == "recursive"
    assert body["chunk_size"] == 25
    assert body["chunk_overlap"] == 5
    assert body["tokenizer"] == "approx-word-punct-v1"
    assert body["total_chunks"] == len(body["chunks"]) > 1
    assert body["total_tokens"] == sum(chunk["token_count"] for chunk in body["chunks"])
    assert [chunk["index"] for chunk in body["chunks"]] == list(range(len(body["chunks"])))
    assert all(chunk["content"].strip() for chunk in body["chunks"])
    assert all(chunk["token_count"] <= 25 for chunk in body["chunks"])


def test_chunking_preview_uses_defaults_and_validates(make_app, settings) -> None:
    client = TestClient(make_app(local_settings=make_settings(storage_dir=settings.storage_dir)))
    defaults = client.post("/api/v1/chunking/preview", json={"text": "Hello RAGForge."})
    assert defaults.status_code == 200
    assert defaults.json()["total_chunks"] == 1

    bad_overlap = client.post(
        "/api/v1/chunking/preview",
        json={"text": "Some text", "chunk_size": 20, "chunk_overlap": 20},
    )
    assert bad_overlap.status_code == 422
    assert bad_overlap.json()["error"]["code"] == "validation_error"

    blank = client.post("/api/v1/chunking/preview", json={"text": "   \n\t "})
    assert blank.status_code == 422

    unsupported = client.post(
        "/api/v1/chunking/preview", json={"text": "Some text", "strategy": "semantic"}
    )
    assert unsupported.status_code == 422


def test_chunking_preview_enforces_max_chars(make_app, settings) -> None:
    settings = make_settings(
        storage_dir=settings.storage_dir,
        max_preview_chars=1000,
    )
    client = TestClient(make_app(local_settings=settings))
    response = client.post("/api/v1/chunking/preview", json={"text": "a" * 1001})
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


def test_embeddings_test_endpoint_uses_fake_provider(make_app, settings) -> None:
    client = TestClient(make_app(local_settings=make_settings(storage_dir=settings.storage_dir)))
    response = client.post("/api/v1/embeddings/test")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["provider"] == "fake"
    assert body["model"] == "fake-hash-v1"
    assert body["dimension"] == 1536
    assert body["latency_ms"] >= 0


def test_chunking_and_embedding_routes_require_api_key_when_configured(make_app, settings) -> None:
    client = TestClient(
        make_app(
            local_settings=make_settings(
                storage_dir=settings.storage_dir,
                api_key="route-secret",
            )
        )
    )
    assert client.post("/api/v1/embeddings/test").status_code == 401
    assert client.post("/api/v1/chunking/preview", json={"text": "hello"}).status_code == 401
    headers = {"Authorization": "Bearer route-secret"}
    assert client.post("/api/v1/embeddings/test", headers=headers).status_code == 200
    assert (
        client.post("/api/v1/chunking/preview", json={"text": "hello"}, headers=headers).status_code
        == 200
    )
