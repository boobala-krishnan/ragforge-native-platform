from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from ragforge.core.config import Settings
from tests.conftest import make_settings
from tests.samples import make_pdf


def _client(make_app, settings: Settings, **overrides) -> TestClient:
    app_settings = make_app_settings(settings, **overrides)
    return TestClient(make_app(local_settings=app_settings))


def make_app_settings(settings: Settings, **overrides) -> Settings:
    base = {
        "storage_dir": settings.storage_dir,
        "chunk_size": 80,
        "chunk_overlap": 10,
    }
    base.update(overrides)
    return make_settings(**base)


def _ingest(client: TestClient, filename: str, content: bytes) -> str:
    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": (filename, content, "application/octet-stream")},
    )
    assert upload.status_code == 201, upload.text
    document_id = upload.json()["document"]["id"]
    ingest = client.post(f"/api/v1/documents/{document_id}/ingest")
    assert ingest.status_code == 202, ingest.text
    status = client.get(f"/api/v1/documents/{document_id}/status").json()
    assert status["status"] == "indexed", status
    return document_id


def test_retrieval_search_returns_ranked_sources_with_metadata(make_app, settings) -> None:
    client = _client(make_app, settings)
    vector_doc = _ingest(
        client,
        "vectors.txt",
        b"pgvector stores embeddings and cosine similarity ranks nearest chunks.",
    )
    cooking_doc = _ingest(
        client,
        "cooking.txt",
        b"Banana bread recipe with cinnamon, flour, sugar, and ripe bananas.",
    )
    pdf_doc = _ingest(
        client,
        "paper.pdf",
        make_pdf(
            [
                "Alpha retrieval content discusses pgvector similarity search.",
                "Beta page discusses citations and grounded answers.",
            ]
        ),
    )

    response = client.post(
        "/api/v1/retrieval/search",
        json={
            "query": "pgvector embeddings cosine similarity ranks",
            "top_k": 4,
            "min_similarity": 0.1,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["query"] == "pgvector embeddings cosine similarity ranks"
    assert body["strategy"] == "vector"
    assert body["top_k"] == 4
    assert body["embedding_model"] == "fake-hash-v1"
    assert body["embedding_dimension"] == 1536
    assert body["min_similarity"] == 0.1
    assert body["total"] == len(body["results"]) >= 1
    assert body["latency_ms"] >= 0

    top = body["results"][0]
    assert top["document_id"] == vector_doc
    assert top["filename"] == "vectors.txt"
    assert top["retrieval_source"] == "vector"
    assert top["score_type"] == "cosine_similarity"
    assert top["distance"] is not None
    assert abs(top["score"] - (1.0 - top["distance"])) < 1e-9
    assert "pgvector" in top["content"]
    assert top["chunk_index"] == 0
    assert top["token_count"] > 0
    assert top["chunk_metadata"]["source"] == "vectors.txt"
    assert top["document_metadata"]["parser"] == "text"
    scores = [item["score"] for item in body["results"]]
    assert scores == sorted(scores, reverse=True)
    assert all(
        item["document_id"] in {vector_doc, cooking_doc, pdf_doc} for item in body["results"]
    )

    pdf_result = next(
        item
        for item in client.post(
            "/api/v1/retrieval/search",
            json={"query": "citations grounded answers", "top_k": 5, "min_similarity": 0.1},
        ).json()["results"]
        if item["document_id"] == pdf_doc
    )
    assert pdf_result["filename"] == "paper.pdf"
    assert pdf_result["page"] == 2
    assert pdf_result["section"] is None
    assert pdf_result["heading_path"] == []


def test_retrieval_filters_are_applied_in_the_query_layer(make_app, settings) -> None:
    client = _client(make_app, settings)
    first_doc = _ingest(
        client,
        "first.txt",
        b"Retrieval with pgvector embeddings and cosine similarity.",
    )
    second_doc = _ingest(
        client,
        "second.txt",
        b"Retrieval with pgvector embeddings and citations.",
    )
    pdf_doc = _ingest(
        client,
        "paper.pdf",
        make_pdf(["Page one retrieval embeddings.", "Page two retrieval citations."]),
    )

    by_documents = client.post(
        "/api/v1/retrieval/search",
        json={
            "query": "retrieval embeddings",
            "top_k": 10,
            "filters": {"document_ids": [second_doc, pdf_doc]},
        },
    ).json()
    assert {item["document_id"] for item in by_documents["results"]} <= {
        second_doc,
        pdf_doc,
    }
    assert by_documents["results"]

    by_filename = client.post(
        "/api/v1/retrieval/search",
        json={
            "query": "retrieval embeddings",
            "top_k": 10,
            "filters": {"filenames": ["first.txt"]},
        },
    ).json()
    assert by_filename["results"]
    assert all(item["filename"] == "first.txt" for item in by_filename["results"])
    assert all(item["document_id"] == first_doc for item in by_filename["results"])

    by_metadata = client.post(
        "/api/v1/retrieval/search",
        json={
            "query": "retrieval citations",
            "top_k": 10,
            "filters": {"metadata": {"page": 2}, "document_ids": [pdf_doc]},
        },
    ).json()
    assert [item["document_id"] for item in by_metadata["results"]] == [pdf_doc]
    assert all(item["page"] == 2 for item in by_metadata["results"])

    contradictory = client.post(
        "/api/v1/retrieval/search",
        json={
            "query": "retrieval embeddings",
            "filters": {"filenames": ["missing.txt"]},
        },
    )
    assert contradictory.status_code == 200
    assert contradictory.json()["results"] == []
    assert contradictory.json()["total"] == 0


def test_retrieval_respects_top_k_min_similarity_and_does_not_mutate(make_app, settings) -> None:
    client = _client(make_app, settings)
    _ingest(client, "a.txt", b"Retrieval retrieval retrieval pgvector embeddings.")
    _ingest(client, "b.txt", b"Completely different content about gardening and soil.")
    before = client.get("/api/v1/documents").json()

    limited = client.post(
        "/api/v1/retrieval/search",
        json={"query": "retrieval pgvector", "top_k": 1, "min_similarity": None},
    )
    assert limited.status_code == 200
    body = limited.json()
    assert body["total"] == 1
    assert body["top_k"] == 1
    assert body["min_similarity"] is None

    strict = client.post(
        "/api/v1/retrieval/search",
        json={"query": "retrieval pgvector", "top_k": 10, "min_similarity": 0.8},
    )
    assert strict.status_code == 200
    assert strict.json()["results"]
    assert all(item["score"] >= 0.8 for item in strict.json()["results"])
    assert all(item["filename"] == "a.txt" for item in strict.json()["results"])

    no_llm_calls = client.post(
        "/api/v1/retrieval/search",
        json={"query": "", "top_k": 10},
    )
    assert no_llm_calls.status_code == 422

    assert client.get("/api/v1/documents").json() == before


def test_retrieval_validation_errors_return_envelope(make_app, settings) -> None:
    client = _client(make_app, settings, retrieval_max_top_k=5)
    cases = [
        {"query": "   "},
        {"query": "valid\x00nul"},
        {"query": "valid\x07bel"},
        {"query": "x" * 2001},
        {"query": "valid", "top_k": 0},
        {"query": "valid", "top_k": 6},
        {"query": "valid", "top_k": 201},
        {"query": "valid", "min_similarity": 1.1},
        {"query": "valid", "min_similarity": -1.1},
        {"query": "valid", "strategy": "semantic"},
        {"query": "valid", "strategy": "hybrid", "hybrid_candidate_k": 0},
        {"query": "valid", "strategy": "hybrid", "hybrid_candidate_k": 201},
        {"query": "valid", "strategy": "hybrid", "rrf_k": 0},
        {"query": "valid", "strategy": "hybrid", "rrf_k": 1001},
        {"query": "valid", "reranker": "cross-encoder"},
        {"query": "valid", "filters": {"document_ids": []}},
        {"query": "valid", "filters": {"metadata": {"bad key!": "x"}}},
        {"query": "valid", "filters": {"metadata": {"nested": {"a": 1}}}},
    ]
    for payload in cases:
        response = client.post("/api/v1/retrieval/search", json=payload)
        assert response.status_code == 422, (payload, response.text)
        body = response.json()
        assert body["error"]["code"] in ("validation_error", "request_validation_error")
        assert body["error"]["request_id"]


def test_retrieval_hybrid_search_reports_rrf_semantics_and_parameters(make_app, settings) -> None:
    client = _client(make_app, settings)
    vector_doc = _ingest(
        client,
        "vectors.txt",
        b"pgvector stores embeddings and cosine similarity ranks nearest chunks.",
    )
    _ingest(
        client,
        "cooking.txt",
        b"Banana bread recipe with cinnamon, flour, sugar, and ripe bananas.",
    )

    response = client.post(
        "/api/v1/retrieval/search",
        json={
            "query": "pgvector embeddings cosine similarity ranks",
            "strategy": "hybrid",
            "top_k": 5,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["strategy"] == "hybrid"
    assert body["top_k"] == 5
    assert body["reranker"] == "none"
    assert body["rerank_candidate_k"] == 20
    assert body["hybrid_candidate_k"] == 20
    assert body["rrf_k"] == 60
    assert body["min_similarity"] is None
    assert body["total"] == len(body["results"]) >= 1
    assert body["results"][0]["document_id"] == vector_doc
    scores = [item["score"] for item in body["results"]]
    assert all(score > 0 for score in scores)
    assert scores == sorted(scores, reverse=True)
    for item in body["results"]:
        assert item["retrieval_source"] == "hybrid"
        assert item["score_type"] == "rrf_score"
        assert item["rerank_score"] is None
        # RRF scores are not cosine similarities; distance is only present when
        # the hit was also a vector candidate.
        assert item["distance"] is None or 0.0 <= item["distance"] <= 2.0
    # top vector hit and top hybrid hit share rank-1 RRF contributions:
    # 1/(rrf_k + 1) from the vector leg + 1/(rrf_k + 1) from the lexical leg.
    assert body["results"][0]["score"] == pytest.approx(2.0 / 61, abs=1e-9)

    overridden = client.post(
        "/api/v1/retrieval/search",
        json={
            "query": "pgvector embeddings cosine similarity ranks",
            "strategy": "hybrid",
            "top_k": 2,
            "hybrid_candidate_k": 7,
            "rrf_k": 10,
        },
    )
    assert overridden.status_code == 200, overridden.text
    over_body = overridden.json()
    assert over_body["hybrid_candidate_k"] == 7
    assert over_body["rrf_k"] == 10
    assert over_body["results"][0]["score"] == pytest.approx(2.0 / 11, abs=1e-9)
    assert over_body["total"] <= 2


def test_retrieval_hybrid_filters_and_lexical_reranker(make_app, settings) -> None:
    client = _client(make_app, settings)
    first_doc = _ingest(
        client,
        "first.txt",
        b"Hybrid retrieval combines lexical and vector candidates.",
    )
    _ingest(
        client,
        "second.txt",
        b"Hybrid retrieval with banana bread and cinnamon.",
    )

    filtered = client.post(
        "/api/v1/retrieval/search",
        json={
            "query": "hybrid retrieval lexical vector",
            "strategy": "hybrid",
            "top_k": 10,
            "hybrid_candidate_k": 10,
            "filters": {"filenames": ["first.txt"]},
        },
    )
    assert filtered.status_code == 200, filtered.text
    filtered_body = filtered.json()
    assert filtered_body["results"]
    assert all(item["document_id"] == first_doc for item in filtered_body["results"])
    assert all(item["retrieval_source"] == "hybrid" for item in filtered_body["results"])

    reranked = client.post(
        "/api/v1/retrieval/search",
        json={
            "query": "hybrid retrieval lexical vector",
            "strategy": "hybrid",
            "top_k": 10,
            "reranker": "lexical",
        },
    )
    assert reranked.status_code == 200, reranked.text
    reranked_body = reranked.json()
    assert reranked_body["reranker"] == "lexical"
    assert reranked_body["results"]
    rerank_scores = [item["rerank_score"] for item in reranked_body["results"]]
    assert all(score is not None and 0.0 <= score <= 1.0 for score in rerank_scores)
    assert rerank_scores == sorted(rerank_scores, reverse=True)
    for item in reranked_body["results"]:
        assert item["retrieval_source"] == "hybrid"
        assert item["score_type"] == "rrf_score"
    # Lexical reranking reorders by query-token coverage without replacing RRF scores.
    assert all(item["score"] > 0 for item in reranked_body["results"])


def test_retrieval_hybrid_min_similarity_only_filters_vector_leg(make_app, settings) -> None:
    client = _client(make_app, settings)
    _ingest(client, "notes.txt", b"zebra quantum orchard lantern")

    strict = client.post(
        "/api/v1/retrieval/search",
        json={
            "query": "zebra zebra zebra zebra zebra quantum orchard lantern",
            "strategy": "hybrid",
            "top_k": 5,
            "min_similarity": 0.999,
            "hybrid_candidate_k": 5,
            "rrf_k": 60,
        },
    )
    assert strict.status_code == 200, strict.text
    body = strict.json()
    assert body["min_similarity"] == 0.999
    # The lexical leg ignores min_similarity (a ts_rank is not a similarity), so
    # a pure lexical candidate can still be returned with score 1/(rrf_k + 1).
    assert body["results"], body
    for item in body["results"]:
        assert item["retrieval_source"] == "hybrid"
        assert item["score_type"] == "rrf_score"
        if item["distance"] is not None:
            assert 1.0 - item["distance"] >= 0.999
        else:
            assert item["score"] == pytest.approx(1.0 / 61, abs=1e-9)


def test_retrieval_route_requires_api_key_when_configured(make_app, settings) -> None:
    client = _client(make_app, settings, api_key="retrieval-secret")
    payload = {"query": "anything"}
    assert client.post("/api/v1/retrieval/search", json=payload).status_code == 401
    response = client.post(
        "/api/v1/retrieval/search",
        json=payload,
        headers={"X-API-Key": "retrieval-secret"},
    )
    assert response.status_code == 200
    assert response.json()["results"] == []
