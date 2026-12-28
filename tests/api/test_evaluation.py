from __future__ import annotations

import json
import uuid
from pathlib import Path

from fastapi.testclient import TestClient

from ragforge.core.config import Settings
from ragforge.core.errors import ProviderUnavailableError
from ragforge.db.records import EvaluationRunRecord
from ragforge.evaluation.ragas_adapter import RagasAdapter
from tests.conftest import make_settings
from tests.fakes import StaticLLMProvider

_SAMPLES = [
    {
        "id": "q-db",
        "question": "Which database and extension does RAGForge use for vectors?",
        "expected_answer": "PostgreSQL with the pgvector extension.",
        "relevant_document_filenames": ["architecture.txt"],
    },
    {
        "id": "q-score",
        "question": "How is the vector retrieval score computed from distance?",
        "expected_answer": "Cosine similarity computed as one minus distance.",
        "relevant_document_filenames": ["retrieval.txt"],
    },
    {
        "id": "q-bread",
        "question": "What ingredients go into banana bread?",
        "expected_answer": "Bananas, cinnamon, flour, and sugar.",
        "relevant_document_filenames": ["cooking.txt"],
    },
]


def _write_dataset(directory: Path, name: str = "api", samples=None, **extra) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": name,
        "version": "2.0.0",
        "description": "API test dataset",
        "samples": samples if samples is not None else _SAMPLES,
        **extra,
    }
    path = directory / f"{name}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _local_settings(
    settings: Settings, dataset_dir: Path, overrides: dict | None = None
) -> Settings:
    values: dict[str, object] = {
        "storage_dir": settings.storage_dir,
        "evaluation_dataset_dir": dataset_dir,
        "chunk_size": 80,
        "chunk_overlap": 10,
    }
    if overrides:
        values.update(overrides)
    return make_settings(**values)


def _client(
    make_app,
    settings,
    *,
    dataset_dir: Path,
    raise_server_exceptions: bool = True,
    overrides: dict | None = None,
    **app_kwargs,
):
    local = _local_settings(settings, dataset_dir, overrides)
    return TestClient(
        make_app(local_settings=local, **app_kwargs),
        raise_server_exceptions=raise_server_exceptions,
    )


def _ingest(
    client: TestClient,
    filename: str,
    content: bytes,
    *,
    headers: dict[str, str] | None = None,
) -> str:
    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": (filename, content, "application/octet-stream")},
        headers=headers,
    )
    assert upload.status_code == 201, upload.text
    document_id = upload.json()["document"]["id"]
    ingest = client.post(f"/api/v1/documents/{document_id}/ingest", headers=headers)
    assert ingest.status_code == 202, ingest.text
    status = client.get(f"/api/v1/documents/{document_id}/status", headers=headers).json()
    assert status["status"] == "indexed", status
    return document_id


def _seed_corpus(client: TestClient, *, headers: dict[str, str] | None = None) -> dict[str, str]:
    return {
        "architecture": _ingest(
            client,
            "architecture.txt",
            b"RAGForge uses PostgreSQL with the pgvector extension for vector storage.",
            headers=headers,
        ),
        "retrieval": _ingest(
            client,
            "retrieval.txt",
            b"Vector retrieval score is cosine similarity computed as one minus cosine distance.",
            headers=headers,
        ),
        "cooking": _ingest(
            client,
            "cooking.txt",
            b"Banana bread with cinnamon, flour, sugar, and ripe bananas.",
            headers=headers,
        ),
    }


def test_run_retrieval_evaluation_returns_accepted_and_completed_results(
    make_app, settings, tmp_path
) -> None:
    dataset_dir = tmp_path / "datasets"
    _write_dataset(dataset_dir)
    client = _client(make_app, settings, dataset_dir=dataset_dir)
    _seed_corpus(client)

    response = client.post(
        "/api/v1/evaluation/run",
        json={"dataset": "api", "evaluation_type": "retrieval", "k_values": [1, 3]},
    )
    assert response.status_code == 202, response.text
    accepted = response.json()
    run_id = accepted["run_id"]
    uuid.UUID(run_id)
    assert accepted["status"] == "running"
    assert accepted["evaluation_type"] == "retrieval"
    assert accepted["created_at"]
    assert accepted["dataset"]["name"] == "api"
    assert accepted["dataset"]["version"] == "2.0.0"
    assert accepted["dataset"]["description"] == "API test dataset"
    assert accepted["dataset"]["source_format"] == "json"
    assert accepted["dataset"]["sample_count"] == 3
    assert len(accepted["dataset"]["sha256"]) == 64

    results_response = client.get(f"/api/v1/evaluation/results/{run_id}")
    assert results_response.status_code == 200, results_response.text
    body = results_response.json()
    assert body["run_id"] == run_id
    assert body["status"] == "completed"
    assert body["dataset_name"] == "api"
    assert body["dataset_version"] == "2.0.0"
    assert body["evaluation_type"] == "retrieval"
    assert body["error_message"] is None
    assert body["created_at"] and body["completed_at"]

    config = body["config"]
    assert config["evaluation_type"] == "retrieval"
    assert config["k_values"] == [1, 3]
    assert config["retrieval"]["strategy"] == "vector"
    assert config["retrieval"]["top_k"] == 3
    assert config["retrieval"]["reranker"] == "none"
    assert config["retrieval"]["embedding_model"] == "fake-hash-v1"
    assert config["retrieval"]["embedding_dimension"] == 1536
    assert config["chunking"]["chunk_size"] == 80
    assert config["chunking"]["chunk_overlap"] == 10
    assert config["chunking"]["tokenizer"] == "approx-word-punct-v1"
    assert config["generation"]["provider"] == "fake"
    assert config["generation"]["prompt_version"] == "grounded-v1"
    assert config["ragas"] == {"requested": False}
    assert config["timestamp"]

    results = body["results"]
    assert results["run_id"] == run_id
    assert results["dataset"]["name"] == "api"
    assert results["metrics_kind"] == {"retrieval": "deterministic"}
    assert results["generation"] is None
    retrieval = results["retrieval"]
    assert retrieval["metrics_kind"] == "deterministic"
    assert retrieval["k_values"] == [1, 3]
    assert set(retrieval["aggregate"]) == {"1", "3"}
    for k in ("1", "3"):
        for metric in ("recall", "precision", "hit_rate", "mrr", "ndcg"):
            aggregate = retrieval["aggregate"][k][metric]
            assert 0.0 <= aggregate["mean"] <= 1.0
            assert aggregate["total"] == 3
            assert 0 <= aggregate["defined"] <= 3
    per_query = retrieval["per_query"]
    assert [entry["id"] for entry in per_query] == ["q-db", "q-score", "q-bread"]
    for entry, filename in zip(
        per_query, ["architecture.txt", "retrieval.txt", "cooking.txt"], strict=True
    ):
        assert entry["relevant"] == [filename]
        assert entry["retrieved"]
        assert entry["retrieved"][0]["filename"] == filename
        assert entry["metrics"]["1"]["hit_rate"] == 1.0
        assert entry["metrics"]["1"]["mrr"] == 1.0
        assert entry["metrics"]["1"]["ndcg"] == 1.0
        assert all("content" not in hit for hit in entry["retrieved"])
    assert results["retrieval"]["label_modes"] == {"document": 3}

    report = body["report_markdown"]
    assert "# RAGForge Evaluation Report" in report
    assert f"**Run ID:** {run_id}" in report
    assert "**Status:** completed" in report
    assert "## Retrieval metrics (deterministic)" in report
    assert "deterministic fake embedding and generation provider(s)" in report
    assert "## Generation signals" not in report
    assert "RAGAS metrics were not evaluated for this run (not_requested)." not in report


def test_run_both_with_ragas_adapter_separates_llm_judged_metrics(
    make_app, settings, tmp_path
) -> None:
    dataset_dir = tmp_path / "datasets"
    _write_dataset(dataset_dir)
    seen: list[list[dict]] = []

    def runner(rows, _llm, _embeddings):
        seen.append(rows)
        return {
            "scores": {
                "faithfulness": 0.75,
                "response_relevancy": 0.5,
                "llm_context_precision_with_reference": 0.25,
                "llm_context_recall": 1.0,
                "factual_correctness": 0.9,
            },
            "per_sample": [{"faithfulness": 0.75} for _row in rows],
        }

    client = _client(
        make_app,
        settings,
        dataset_dir=dataset_dir,
        ragas_adapter=RagasAdapter(runner=runner),
    )
    _seed_corpus(client)

    response = client.post(
        "/api/v1/evaluation/run",
        json={
            "dataset": "api",
            "evaluation_type": "both",
            "k_values": [2],
            "use_ragas": True,
        },
    )
    assert response.status_code == 202, response.text
    run_id = response.json()["run_id"]
    body = client.get(f"/api/v1/evaluation/results/{run_id}").json()
    assert body["status"] == "completed", body
    assert body["config"]["ragas"]["requested"] is True
    assert body["config"]["ragas"]["adapter"] == "ragas"
    assert body["config"]["ragas"]["transport"] == "injected_runner"
    assert body["config"]["ragas"]["evaluator_llm"] is None
    assert "ragas_version" in body["config"]["ragas"]
    results = body["results"]
    assert results["metrics_kind"] == {
        "retrieval": "deterministic",
        "generation_deterministic": "deterministic",
        "generation_ragas": "llm_judged",
    }
    generation = results["generation"]
    deterministic = generation["deterministic"]
    assert deterministic["metrics_kind"] == "deterministic"
    assert deterministic["samples"] == 3
    assert deterministic["answered_samples"] == 3
    assert deterministic["abstained_samples"] == 0
    assert deterministic["llm_calls"] == 3
    assert deterministic["samples_with_invalid_citations"] == 0
    assert deterministic["avg_citations_per_answer"] >= 1.0
    assert len(generation["per_query"]) == 3
    for entry in generation["per_query"]:
        assert entry["abstained"] is False
        assert entry["citations"]
        assert entry["generation"]["called"] is True
        assert all("content" not in source for source in entry["sources"])
    assert results["retrieval"]["aggregate"]["2"]["hit_rate"]["mean"] == 1.0

    ragas = generation["ragas"]
    assert ragas["evaluated"] is True
    assert ragas["metrics_kind"] == "llm_judged"
    assert ragas["adapter"] == "ragas"
    assert ragas["provenance"]["transport"] == "injected_runner"
    assert ragas["skipped_sample_ids"] == []
    assert ragas["skipped_count"] == 0
    assert set(ragas["scores"]) == {
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "answer_correctness",
    }
    assert ragas["scores"]["answer_relevancy"] == 0.5
    assert ragas["scores"]["context_precision"] == 0.25
    assert [row["sample_id"] for row in ragas["per_sample"]] == [
        "q-db",
        "q-score",
        "q-bread",
    ]
    assert len(seen) == 1 and len(seen[0]) == 3
    assert all(row["reference"] and row["retrieved_contexts"] for row in seen[0])
    assert all("user_input" in row and "response" in row for row in seen[0])

    report = body["report_markdown"]
    assert "### RAGAS metrics (LLM-judged)" in report
    assert "Metric kind: **llm_judged**" in report
    assert "| faithfulness | 0.7500 |" in report
    assert "RAGAS requested:** yes" in report


def test_evaluation_request_validation_and_no_run_is_created(
    make_app, settings, repository, tmp_path
) -> None:
    dataset_dir = tmp_path / "datasets"
    _write_dataset(dataset_dir)
    _write_dataset(
        dataset_dir,
        "no_answers",
        samples=[
            {
                "id": "q",
                "question": "Question without expected answer?",
                "relevant_document_filenames": ["architecture.txt"],
            }
        ],
    )
    client = _client(make_app, settings, dataset_dir=dataset_dir)

    missing = client.post("/api/v1/evaluation/run", json={"dataset": "does_not_exist"})
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"
    assert "Traceback" not in missing.text

    cases = [
        {},
        {"dataset": "../api"},
        {"dataset": "api", "evaluation_type": "ragas"},
        {"dataset": "api", "k_values": []},
        {"dataset": "api", "k_values": [0, 1]},
        {"dataset": "api", "k_values": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]},
        {"dataset": "api", "k_values": [51]},
        {"dataset": "api", "min_similarity": 2.0},
        {"dataset": "api", "strategy": "semantic"},
        {"dataset": "api", "reranker": "cross-encoder"},
        {"dataset": "api", "filters": {"metadata": {"bad key!": "x"}}},
        {"dataset": "no_answers", "evaluation_type": "generation"},
        {"dataset": "no_answers", "evaluation_type": "both"},
        {"dataset": "api", "use_ragas": True},
        {"dataset": "api", "evaluation_type": "generation", "use_ragas": True},
    ]
    for payload in cases:
        response = client.post("/api/v1/evaluation/run", json=payload)
        assert response.status_code == 422, (payload, response.text)
        error = response.json()["error"]
        assert error["code"] == "validation_error", (payload, response.text)
        assert error["message"]
        assert error["request_id"]
        assert "Traceback" not in response.text

    # No failed validation should have persisted an evaluation run.
    assert repository._evaluation_runs == {}


def test_hybrid_retrieval_with_reranker_evaluation_records_config_and_results(
    make_app, settings, tmp_path
) -> None:
    dataset_dir = tmp_path / "datasets"
    _write_dataset(dataset_dir)
    client = _client(
        make_app,
        settings,
        dataset_dir=dataset_dir,
        overrides={"hybrid_candidate_k": 8, "rrf_k": 40, "rerank_candidate_k": 8},
    )
    _seed_corpus(client)

    response = client.post(
        "/api/v1/evaluation/run",
        json={
            "dataset": "api",
            "evaluation_type": "retrieval",
            "k_values": [1, 3],
            "strategy": "hybrid",
            "reranker": "lexical",
        },
    )
    assert response.status_code == 202, response.text
    run_id = response.json()["run_id"]

    body = client.get(f"/api/v1/evaluation/results/{run_id}").json()
    assert body["status"] == "completed", body.get("error_message")
    retrieval_cfg = body["config"]["retrieval"]
    assert retrieval_cfg["strategy"] == "hybrid"
    assert retrieval_cfg["reranker"] == "lexical"
    assert retrieval_cfg["hybrid_candidate_k"] == 8
    assert retrieval_cfg["rrf_k"] == 40
    assert retrieval_cfg["rerank_candidate_k"] == 8
    assert retrieval_cfg["min_similarity"] is None
    assert retrieval_cfg["top_k"] == 3

    retrieval = body["results"]["retrieval"]
    assert retrieval["k_values"] == [1, 3]
    for entry in retrieval["per_query"]:
        assert entry["retrieved"], entry
        for hit in entry["retrieved"]:
            assert hit["retrieval_source"] == "hybrid"
            assert hit["score_type"] == "rrf_score"
            assert hit["score"] > 0
            assert hit["rerank_score"] is not None and 0.0 <= hit["rerank_score"] <= 1.0
        assert [hit["rerank_score"] for hit in entry["retrieved"]] == sorted(
            (hit["rerank_score"] for hit in entry["retrieved"]), reverse=True
        )
    # Both mode also persists score semantics on generation sources.
    both_response = client.post(
        "/api/v1/evaluation/run",
        json={
            "dataset": "api",
            "evaluation_type": "both",
            "k_values": [1],
            "strategy": "hybrid",
            "reranker": "lexical",
        },
    )
    assert both_response.status_code == 202, both_response.text
    both_body = client.get(f"/api/v1/evaluation/results/{both_response.json()['run_id']}").json()
    assert both_body["status"] == "completed", both_body.get("error_message")
    for entry in both_body["results"]["generation"]["per_query"]:
        assert entry["sources"], entry
        for source in entry["sources"]:
            assert source["retrieval_source"] == "hybrid"
            assert source["score_type"] == "rrf_score"
            assert "distance" in source
            assert source["rerank_score"] is not None

    report = body["report_markdown"]
    assert "strategy=hybrid" in report
    assert "reranker=lexical" in report
    assert "hybrid_candidate_k=8" in report
    assert "rrf_k=40" in report


def test_results_unknown_run_invalid_id_and_running_state(
    make_app, settings, repository, tmp_path
) -> None:
    dataset_dir = tmp_path / "datasets"
    client = _client(make_app, settings, dataset_dir=dataset_dir)

    unknown = client.get(f"/api/v1/evaluation/results/{uuid.uuid4()}")
    assert unknown.status_code == 404
    assert unknown.json()["error"]["code"] == "not_found"
    assert "Traceback" not in unknown.text

    invalid = client.get("/api/v1/evaluation/results/not-a-uuid")
    assert invalid.status_code == 422
    assert invalid.json()["error"]["code"] == "validation_error"

    run_id = uuid.uuid4()
    repository.add_evaluation_run(
        EvaluationRunRecord(
            id=run_id,
            status="running",
            dataset_name="api",
            dataset_version="2.0.0",
            config={"evaluation_type": "retrieval"},
        )
    )
    pending = client.get(f"/api/v1/evaluation/results/{run_id}")
    assert pending.status_code == 200
    body = pending.json()
    assert body["status"] == "running"
    assert body["evaluation_type"] == "retrieval"
    assert body["results"] is None
    assert body["report_markdown"] is None
    assert body["error_message"] is None
    assert body["completed_at"] is None
    assert body["config"]["evaluation_type"] == "retrieval"


def test_background_evaluation_failure_is_recorded_safely(make_app, settings, tmp_path) -> None:
    dataset_dir = tmp_path / "datasets"
    _write_dataset(dataset_dir)

    domain = StaticLLMProvider(
        error=ProviderUnavailableError("Chat provider is unavailable after retries")
    )
    client = _client(make_app, settings, dataset_dir=dataset_dir, llm_provider=domain)
    _seed_corpus(client)
    accepted = client.post(
        "/api/v1/evaluation/run",
        json={"dataset": "api", "evaluation_type": "generation"},
    )
    assert accepted.status_code == 202
    run = client.get(f"/api/v1/evaluation/results/{accepted.json()['run_id']}").json()
    assert run["status"] == "failed"
    assert run["results"] is None
    assert run["report_markdown"] is None
    assert run["error_message"] == "Chat provider is unavailable after retries"
    assert run["completed_at"] is not None
    assert run["config"]["evaluation_type"] == "generation"

    crashing = StaticLLMProvider(error=RuntimeError("password=supersecret at D:\\private\\llm.py"))
    crash_client = _client(
        make_app,
        settings,
        dataset_dir=dataset_dir,
        llm_provider=crashing,
        raise_server_exceptions=False,
    )
    accepted = crash_client.post(
        "/api/v1/evaluation/run",
        json={"dataset": "api", "evaluation_type": "both", "k_values": [1]},
    )
    assert accepted.status_code == 202
    crash_run = crash_client.get(f"/api/v1/evaluation/results/{accepted.json()['run_id']}")
    assert crash_run.status_code == 200
    crash_body = crash_run.json()
    assert crash_body["status"] == "failed"
    assert crash_body["error_message"] == "Evaluation failed due to an internal error"
    assert "supersecret" not in crash_run.text
    assert "D:\\private" not in crash_run.text
    assert "Traceback" not in crash_run.text


def test_filters_and_min_similarity_semantics_through_api(make_app, settings, tmp_path) -> None:
    dataset_dir = tmp_path / "datasets"
    _write_dataset(
        dataset_dir,
        samples=[
            {
                "id": "q-doc",
                "question": "Which database and extension does RAGForge use for vectors?",
                "expected_answer": "PostgreSQL with pgvector.",
                "relevant_document_filenames": ["architecture.txt"],
            },
            {
                "id": "q-filtered-out",
                "question": "What about bread?",
                "expected_answer": "It is filtered out.",
                "relevant_document_filenames": ["architecture.txt"],
            },
        ],
    )
    client = _client(
        make_app,
        settings,
        dataset_dir=dataset_dir,
        overrides={"retrieval_min_similarity": 0.99},
    )
    docs = _seed_corpus(client)

    response = client.post(
        "/api/v1/evaluation/run",
        json={
            "dataset": "api",
            "evaluation_type": "retrieval",
            "k_values": [1],
            "filters": {"filenames": ["architecture.txt"]},
        },
    )
    assert response.status_code == 202, response.text
    body = client.get(f"/api/v1/evaluation/results/{response.json()['run_id']}").json()
    config = body["config"]["retrieval"]
    assert config["min_similarity"] == 0.99
    assert config["filters"] == {"filenames": ["architecture.txt"]}
    per_query = body["results"]["retrieval"]["per_query"]
    assert [entry["id"] for entry in per_query] == ["q-doc", "q-filtered-out"]
    assert all(
        hit["filename"] == "architecture.txt" for entry in per_query for hit in entry["retrieved"]
    )
    # The strict configured min_similarity filters out both queries entirely.
    assert per_query[0]["retrieved"] == []
    assert per_query[0]["metrics"]["1"]["recall"] == 0.0
    assert per_query[1]["retrieved"] == []
    assert per_query[1]["metrics"]["1"]["recall"] == 0.0
    assert body["results"]["retrieval"]["aggregate"]["1"]["hit_rate"]["mean"] == 0.0

    # Omitting min_similarity still uses the strict configured default.
    defaulted = client.post(
        "/api/v1/evaluation/run",
        json={
            "dataset": "api",
            "evaluation_type": "retrieval",
            "k_values": [1],
            "filters": {"document_ids": [docs["architecture"]]},
        },
    )
    assert defaulted.status_code == 202
    defaulted_body = client.get(f"/api/v1/evaluation/results/{defaulted.json()['run_id']}").json()
    assert defaulted_body["config"]["retrieval"]["min_similarity"] == 0.99
    assert defaulted_body["results"]["retrieval"]["per_query"][0]["retrieved"] == []

    # An explicit numeric override loosens the threshold.
    loosened = client.post(
        "/api/v1/evaluation/run",
        json={
            "dataset": "api",
            "evaluation_type": "retrieval",
            "k_values": [1],
            "min_similarity": 0.0,
            "filters": {"document_ids": [docs["architecture"]]},
        },
    )
    assert loosened.status_code == 202
    loosened_body = client.get(f"/api/v1/evaluation/results/{loosened.json()['run_id']}").json()
    assert loosened_body["config"]["retrieval"]["min_similarity"] == 0.0
    assert len(loosened_body["results"]["retrieval"]["per_query"][0]["retrieved"]) == 1
    assert len(loosened_body["results"]["retrieval"]["per_query"][1]["retrieved"]) == 1

    # Explicit min_similarity null disables the configured default.
    disabled = client.post(
        "/api/v1/evaluation/run",
        json={
            "dataset": "api",
            "evaluation_type": "retrieval",
            "k_values": [1],
            "min_similarity": None,
            "filters": {"document_ids": [docs["architecture"]]},
        },
    )
    assert disabled.status_code == 202
    disabled_body = client.get(f"/api/v1/evaluation/results/{disabled.json()['run_id']}").json()
    assert disabled_body["config"]["retrieval"]["min_similarity"] is None
    assert disabled_body["config"]["retrieval"]["filters"] == {
        "document_ids": [docs["architecture"]]
    }
    assert len(disabled_body["results"]["retrieval"]["per_query"][1]["retrieved"]) == 1


def test_evaluation_routes_require_api_key_and_are_documented(make_app, settings, tmp_path) -> None:
    dataset_dir = tmp_path / "datasets"
    _write_dataset(dataset_dir)
    local = _local_settings(settings, dataset_dir, {"api_key": "eval-secret"})
    app = make_app(local_settings=local)
    client = TestClient(app)
    headers = {"Authorization": "Bearer eval-secret"}
    _seed_corpus(client, headers=headers)

    body = {"dataset": "api", "evaluation_type": "retrieval"}
    unauthorized = client.post("/api/v1/evaluation/run", json=body)
    assert unauthorized.status_code == 401
    assert unauthorized.json()["error"]["code"] == "authentication_required"
    run_id = uuid.uuid4()
    unauthorized_get = client.get(f"/api/v1/evaluation/results/{run_id}")
    assert unauthorized_get.status_code == 401

    accepted = client.post("/api/v1/evaluation/run", json=body, headers=headers)
    assert accepted.status_code == 202
    run = client.get(f"/api/v1/evaluation/results/{accepted.json()['run_id']}", headers=headers)
    assert run.status_code == 200
    assert run.json()["status"] == "completed"
    api_key_header = client.post(
        "/api/v1/evaluation/run", json=body, headers={"X-API-Key": "eval-secret"}
    )
    assert api_key_header.status_code == 202

    openapi = client.get("/openapi.json").json()
    paths = openapi["paths"]
    assert "post" in paths["/api/v1/evaluation/run"]
    assert "get" in paths["/api/v1/evaluation/results/{run_id}"]
    schemas = openapi["components"]["schemas"]
    assert "EvaluationRunRequest" in schemas
    assert "EvaluationRunResponse" in schemas
