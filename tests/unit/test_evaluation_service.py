from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

from ragforge.core.errors import AppValidationError, NotFoundError, ProviderError
from ragforge.db.memory_repository import InMemoryRepository
from ragforge.db.records import ChunkRecord, DocumentRecord
from ragforge.db.repository import RetrievalFilters
from ragforge.embeddings.base import EmbeddingProvider
from ragforge.embeddings.fake import FakeEmbeddingProvider
from ragforge.evaluation.ragas_adapter import RagasAdapter
from ragforge.evaluation.report import render_report_markdown
from ragforge.evaluation.service import EvaluationService
from ragforge.generation.fake import FakeLLMProvider
from tests.conftest import make_settings
from tests.fakes import StaticLLMProvider

DIM = 64


class CountingEmbeddingProvider(EmbeddingProvider):
    name = "fake"
    model = "fake-hash-v1"

    def __init__(self, *, dimension: int = DIM, error: Exception | None = None) -> None:
        self.dimension = dimension
        self.error = error
        self._inner = FakeEmbeddingProvider(dimension=dimension, model="fake-hash-v1")
        self.calls: list[list[str]] = []

    def embed(self, texts):
        self.calls.append(list(texts))
        if self.error is not None:
            raise self.error
        return self._inner.embed(texts)


def _settings(**overrides):
    defaults: dict[str, object] = {
        "embedding_dimension": DIM,
        "retrieval_top_k": 3,
        "retrieval_max_top_k": 10,
        "chunk_size": 80,
        "chunk_overlap": 10,
        "llm_temperature": 0.2,
        "llm_max_tokens": 300,
    }
    defaults.update(overrides)
    return make_settings(**defaults)


def _seed(repo: InMemoryRepository, provider: EmbeddingProvider):
    """Seed three indexed documents, one pending document, and return ids/chunks."""
    docs: dict[str, DocumentRecord] = {}
    for index, (filename, checksum) in enumerate(
        [
            ("architecture.txt", "a" * 64),
            ("retrieval.txt", "b" * 64),
            ("cooking.txt", "c" * 64),
        ]
    ):
        docs[filename] = repo.add_document(
            DocumentRecord(
                id=uuid.uuid4(),
                filename=filename,
                content_type="text/plain",
                size_bytes=100,
                checksum_sha256=checksum,
                storage_key=f"{uuid.uuid4().hex}.txt",
                status="indexed",
                metadata={"order": index},
            )
        )
    pending = repo.add_document(
        DocumentRecord(
            id=uuid.uuid4(),
            filename="pending.txt",
            content_type="text/plain",
            size_bytes=100,
            checksum_sha256="d" * 64,
            storage_key=f"{uuid.uuid4().hex}.txt",
            status="uploaded",
        )
    )
    contents = [
        ("architecture.txt", "RAGForge uses PostgreSQL with the pgvector extension for vectors."),
        ("architecture.txt", "RAGForge supports PDF, DOCX, TXT, Markdown, HTML, and CSV uploads."),
        (
            "retrieval.txt",
            "Vector retrieval score is cosine similarity computed as one minus distance.",
        ),
        (
            "retrieval.txt",
            "Documents with different embedding models are filtered in the database query.",
        ),
        ("cooking.txt", "Banana bread with cinnamon, flour, sugar, and ripe bananas."),
        ("pending.txt", "Pending documents are not indexed and never returned."),
    ]
    vectors = provider.embed([content for _, content in contents])
    chunks: dict[uuid.UUID, list[ChunkRecord]] = {}
    by_filename: dict[str, list[ChunkRecord]] = {}
    for (filename, content), vector in zip(contents, vectors, strict=True):
        doc = pending if filename == "pending.txt" else docs[filename]
        chunk = ChunkRecord(
            id=uuid.uuid4(),
            document_id=doc.id,
            chunk_index=len(chunks.get(doc.id, [])),
            content=content,
            token_count=len(content.split()),
            metadata={"source": filename},
            embedding=vector,
            embedding_provider="fake",
            embedding_model="fake-hash-v1",
            embedding_dimension=DIM,
        )
        chunks.setdefault(doc.id, []).append(chunk)
        by_filename.setdefault(filename, []).append(chunk)
    for doc_id, records in chunks.items():
        repo.replace_chunks(doc_id, records)
    return docs, pending, by_filename


def _write_dataset(directory: Path, name: str, samples: list[dict], **extra) -> None:
    payload = {"name": name, "version": "1.0.0", **extra, "samples": samples}
    (directory / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")


def _doc_samples(by_filename) -> list[dict]:
    del by_filename
    return [
        {
            "id": "q-arch",
            "question": "Which database and vector extension does RAGForge use?",
            "expected_answer": "PostgreSQL with the pgvector extension.",
            "relevant_document_filenames": ["architecture.txt"],
        },
        {
            "id": "q-retrieval",
            "question": "How is the vector retrieval score computed?",
            "expected_answer": "Cosine similarity computed as one minus distance.",
            "relevant_document_filenames": ["retrieval.txt"],
        },
        {
            "id": "q-cooking",
            "question": "What goes into banana bread?",
            "expected_answer": "Bananas, cinnamon, flour, and sugar.",
            "relevant_document_filenames": ["cooking.txt"],
        },
    ]


def _service(
    tmp_path: Path,
    provider: EmbeddingProvider,
    llm_provider=None,
    *,
    ragas_adapter=None,
    settings=None,
) -> EvaluationService:
    return EvaluationService(
        settings=settings or _settings(),
        embedding_provider=provider,
        llm_provider=llm_provider or FakeLLMProvider(),
        ragas_adapter=ragas_adapter,
        dataset_dir=tmp_path,
    )


def test_plan_run_validates_and_resolves_defaults(tmp_path) -> None:
    provider = CountingEmbeddingProvider()
    service = _service(
        tmp_path,
        provider,
        settings=_settings(retrieval_min_similarity=0.25, retrieval_strategy="vector"),
    )
    _write_dataset(tmp_path, "mini", _doc_samples({}))

    plan = service.plan_run(dataset="mini")
    assert plan.evaluation_type == "retrieval"
    assert plan.k_values == (1, 3, 5)
    assert plan.fetch_k == 5
    assert plan.strategy == "vector"
    assert plan.min_similarity == 0.25
    assert plan.filters is None
    assert plan.use_ragas is False
    assert plan.reranker == "none"
    assert plan.hybrid_candidate_k == 20
    assert plan.rrf_k == 60
    assert plan.rerank_candidate_k == 20
    assert plan.dataset.name == "mini"

    hybrid_plan = service.plan_run(dataset="mini", strategy="hybrid", reranker="lexical")
    assert hybrid_plan.strategy == "hybrid"
    assert hybrid_plan.reranker == "lexical"
    assert hybrid_plan.hybrid_candidate_k == 20
    assert hybrid_plan.rrf_k == 60
    assert hybrid_plan.rerank_candidate_k == 20

    disabled = service.plan_run(dataset="mini", min_similarity=None)
    assert disabled.min_similarity is None
    explicit = service.plan_run(dataset="mini", min_similarity=0.5, k_values=[5, 1, 5, 3])
    assert explicit.min_similarity == 0.5
    assert explicit.k_values == (1, 3, 5)

    filters = RetrievalFilters(filenames=["architecture.txt"])
    with pytest.raises(AppValidationError, match="generation|expected_answer"):
        service.plan_run(dataset="mini", evaluation_type="retrieval", use_ragas=True)
    generation_plan = service.plan_run(
        dataset="mini",
        evaluation_type="generation",
        filters=filters,
        k_values=[2],
    )
    assert generation_plan.fetch_k == 2
    assert generation_plan.filters == filters


def test_plan_run_rejects_invalid_requests(tmp_path) -> None:
    provider = CountingEmbeddingProvider()
    service = _service(tmp_path, provider)
    _write_dataset(tmp_path, "mini", _doc_samples({}))
    _write_dataset(
        tmp_path,
        "no-answers",
        [{"id": "q", "question": "Q?", "relevant_document_filenames": ["a.txt"]}],
    )

    with pytest.raises(NotFoundError):
        service.plan_run(dataset="missing")
    with pytest.raises(AppValidationError):
        service.plan_run(dataset="../mini")
    with pytest.raises(AppValidationError, match="evaluation_type"):
        service.plan_run(dataset="mini", evaluation_type="ragas")
    for bad_k in ([], [0], [11], [1] * 11):
        with pytest.raises(AppValidationError, match="k_values"):
            service.plan_run(dataset="mini", k_values=bad_k)
    with pytest.raises(AppValidationError, match="Unsupported"):
        service.plan_run(dataset="mini", strategy="semantic")
    with pytest.raises(AppValidationError, match="Unsupported"):
        service.plan_run(dataset="mini", strategy="")
    with pytest.raises(AppValidationError, match="Unsupported reranker"):
        service.plan_run(dataset="mini", strategy="hybrid", reranker="cross-encoder")
    with pytest.raises(AppValidationError, match="min_similarity"):
        service.plan_run(dataset="mini", min_similarity=1.5)
    for evaluation_type in ("generation", "both"):
        with pytest.raises(AppValidationError, match="expected_answer"):
            service.plan_run(dataset="no-answers", evaluation_type=evaluation_type)
    with pytest.raises(AppValidationError, match="RAGAS evaluation is not configured"):
        service.plan_run(dataset="mini", evaluation_type="generation", use_ragas=True)


def test_plan_run_rejects_unavailable_or_inapplicable_ragas(tmp_path) -> None:
    provider = CountingEmbeddingProvider()
    _write_dataset(tmp_path, "mini", _doc_samples({}))
    unavailable = RagasAdapter(evaluator_llm=object(), evaluator_embeddings=object())
    if not unavailable.is_available:
        service = _service(tmp_path, provider, ragas_adapter=unavailable)
        with pytest.raises(AppValidationError, match="RAGAS evaluation is not configured"):
            service.plan_run(dataset="mini", evaluation_type="generation", use_ragas=True)

    runner = lambda rows, llm, embeddings: {"scores": {"faithfulness": 1.0}}  # noqa: E731
    configured = RagasAdapter(runner=runner)
    service = _service(tmp_path, provider, ragas_adapter=configured)
    with pytest.raises(AppValidationError, match="generation"):
        service.plan_run(dataset="mini", evaluation_type="retrieval", use_ragas=True)
    plan = service.plan_run(dataset="mini", evaluation_type="both", use_ragas=True)
    assert plan.use_ragas is True


def test_create_run_persists_running_config_snapshot(tmp_path) -> None:
    provider = CountingEmbeddingProvider()
    llm = StaticLLMProvider("Answer [1].")
    service = _service(tmp_path, provider, llm, settings=_settings(retrieval_min_similarity=0.15))
    _write_dataset(tmp_path, "mini", _doc_samples({}))
    repo = InMemoryRepository()
    filters = RetrievalFilters(
        document_ids=[uuid.UUID(int=1)], filenames=["architecture.txt"], metadata={"page": 1}
    )

    plan = service.plan_run(
        dataset="mini",
        evaluation_type="both",
        k_values=[1, 4],
        min_similarity=None,
        filters=filters,
    )
    run = service.create_run(repo, plan)

    stored = repo.get_evaluation_run(run.id)
    assert stored is not None
    assert stored.status == "running"
    assert stored.dataset_name == "mini"
    assert stored.dataset_version == "1.0.0"
    assert stored.results is None
    assert stored.report_markdown is None
    assert stored.completed_at is None

    config = stored.config
    assert config["dataset"]["name"] == "mini"
    assert config["dataset"]["version"] == "1.0.0"
    assert config["dataset"]["sample_count"] == 3
    assert len(config["dataset"]["sha256"]) == 64
    assert config["evaluation_type"] == "both"
    assert config["k_values"] == [1, 4]
    assert config["retrieval"] == {
        "strategy": "vector",
        "top_k": 4,
        "min_similarity": None,
        "filters": {
            "document_ids": [str(uuid.UUID(int=1))],
            "filenames": ["architecture.txt"],
            "metadata": {"page": 1},
        },
        "reranker": "none",
        "hybrid_candidate_k": 20,
        "rrf_k": 60,
        "rerank_candidate_k": 20,
        "embedding_provider": "fake",
        "embedding_model": "fake-hash-v1",
        "embedding_dimension": DIM,
    }
    assert config["chunking"] == {
        "strategy": "recursive",
        "chunk_size": 80,
        "chunk_overlap": 10,
        "tokenizer": "approx-word-punct-v1",
    }
    assert config["generation"] == {
        "provider": "stub",
        "model": "stub-model",
        "prompt_version": "grounded-v1",
        "temperature": 0.2,
        "max_tokens": 300,
    }
    assert config["ragas"] == {"requested": False}
    assert isinstance(config["timestamp"], str) and config["timestamp"]
    assert stored.created_at.tzinfo is not None


def test_execute_hybrid_retrieval_with_reranker_records_config_and_rrf_results(tmp_path) -> None:
    provider = CountingEmbeddingProvider()
    settings = _settings(
        retrieval_strategy="hybrid",
        retrieval_reranker="lexical",
        hybrid_candidate_k=6,
        rrf_k=30,
        rerank_candidate_k=6,
    )
    service = _service(tmp_path, provider, settings=settings)
    _write_dataset(tmp_path, "mini", _doc_samples({}))
    repo = InMemoryRepository()
    _seed(repo, provider)

    plan = service.plan_run(dataset="mini", k_values=[1, 3])
    assert plan.strategy == "hybrid"
    assert plan.reranker == "lexical"
    run = service.create_run(repo, plan)

    retrieval_cfg = run.config["retrieval"]
    assert retrieval_cfg["strategy"] == "hybrid"
    assert retrieval_cfg["reranker"] == "lexical"
    assert retrieval_cfg["hybrid_candidate_k"] == 6
    assert retrieval_cfg["rrf_k"] == 30
    assert retrieval_cfg["rerank_candidate_k"] == 6

    completed = service.execute_run(repo, run.id, plan)
    assert completed is not None
    assert completed.status == "completed"
    results = completed.results
    assert results is not None
    retrieval = results["retrieval"]
    assert retrieval["k_values"] == [1, 3]
    assert set(retrieval["aggregate"]) == {"1", "3"}
    for entry in retrieval["per_query"]:
        assert entry["retrieved"], entry
        for hit in entry["retrieved"]:
            assert hit["retrieval_source"] == "hybrid"
            assert hit["score_type"] == "rrf_score"
            assert hit["score"] > 0
            assert hit["rerank_score"] is not None and 0.0 <= hit["rerank_score"] <= 1.0
        rerank_scores = [hit["rerank_score"] for hit in entry["retrieved"]]
        assert rerank_scores == sorted(rerank_scores, reverse=True)
        assert all("content" not in hit for hit in entry["retrieved"])

    report = completed.report_markdown
    assert report is not None
    assert "strategy=hybrid" in report
    assert "reranker=lexical" in report
    assert "hybrid_candidate_k=6" in report
    assert "rrf_k=30" in report
    assert "rerank_candidate_k=6" in report

    # Hybrid retrieval-only runs still evaluate generation when requested, using
    # the same retrieval settings.
    both_plan = service.plan_run(dataset="mini", evaluation_type="both", k_values=[1, 3])
    both_run = service.create_run(repo, both_plan)
    both_completed = service.execute_run(repo, both_run.id, both_plan)
    assert both_completed is not None
    assert both_completed.status == "completed"
    assert both_completed.results is not None
    for entry in both_completed.results["generation"]["per_query"]:
        assert entry["sources"], entry
        assert all(source["retrieval_source"] == "hybrid" for source in entry["sources"])
        assert all(source["score_type"] == "rrf_score" for source in entry["sources"])
        assert all(source["rerank_score"] is not None for source in entry["sources"])


def test_execute_retrieval_run_computes_deterministic_metrics_and_report(tmp_path) -> None:
    provider = CountingEmbeddingProvider()
    service = _service(tmp_path, provider)
    _write_dataset(tmp_path, "mini", _doc_samples({}))
    repo = InMemoryRepository()
    docs, pending, by_filename = _seed(repo, provider)
    provider.calls.clear()

    plan = service.plan_run(dataset="mini", k_values=[1, 3])
    run = service.create_run(repo, plan)
    completed = service.execute_run(repo, run.id, plan)

    assert completed is not None
    assert completed.status == "completed"
    assert completed.completed_at is not None
    assert completed.error_message is None
    assert completed.report_markdown is not None
    assert len(provider.calls) == 3  # one query embedding per sample
    assert all(len(call) == 1 for call in provider.calls)

    results = completed.results
    assert results is not None
    assert results["run_id"] == str(run.id)
    assert results["dataset"]["name"] == "mini"
    assert results["evaluation_type"] == "retrieval"
    assert results["metrics_kind"] == {"retrieval": "deterministic"}
    assert results["generation"] is None
    assert results["total_latency_ms"] >= 0

    retrieval = results["retrieval"]
    assert retrieval["metrics_kind"] == "deterministic"
    assert retrieval["label_modes"] == {"document": 3}
    assert retrieval["k_values"] == [1, 3]
    assert set(retrieval["aggregate"]) == {"1", "3"}
    per_query = retrieval["per_query"]
    assert [entry["id"] for entry in per_query] == ["q-arch", "q-retrieval", "q-cooking"]
    for entry in per_query:
        assert entry["label_mode"] == "document"
        assert entry["document_label_field"] == "filename"
        assert entry["question"]
        assert entry["relevant"]
        assert entry["retrieval_latency_ms"] >= 0
        assert [hit["rank"] for hit in entry["retrieved"]] == list(
            range(1, len(entry["retrieved"]) + 1)
        )
        assert all("content" not in hit for hit in entry["retrieved"])
        assert all(hit["score_type"] == "cosine_similarity" for hit in entry["retrieved"])
        assert set(entry["metrics"]) == {"1", "3"}
        for k in ("1", "3"):
            assert set(entry["metrics"][k]) == {"recall", "precision", "hit_rate", "mrr", "ndcg"}

    for k in ("1", "3"):
        for metric in ("recall", "precision", "hit_rate", "mrr", "ndcg"):
            aggregate = retrieval["aggregate"][k][metric]
            values = [entry["metrics"][k][metric] for entry in per_query]
            defined = [value for value in values if value is not None]
            assert aggregate["total"] == 3
            assert aggregate["defined"] == len(defined)
            expected = round(sum(defined) / len(defined), 6) if defined else None
            assert aggregate["mean"] == expected

    assert all(
        entry["retrieved"][0]["filename"] in {"architecture.txt", "retrieval.txt", "cooking.txt"}
        for entry in per_query
    )
    # Pending documents never appear; internal storage keys never leak.
    serialized = json.dumps(results)
    assert "pending.txt" not in serialized
    assert docs["architecture.txt"].storage_key not in serialized
    assert pending.id not in {
        uuid.UUID(entry["retrieved"][0]["document_id"]) for entry in per_query if entry["retrieved"]
    }
    assert "RAGForge uses PostgreSQL with the pgvector extension for vectors." not in serialized
    _ = by_filename

    report = completed.report_markdown
    assert "# RAGForge Evaluation Report" in report
    assert f"**Run ID:** {run.id}" in report
    assert "**Status:** completed" in report
    assert "**Dataset:** mini (version 1.0.0)" in report
    assert "## Retrieval metrics (deterministic)" in report
    assert "| K | Recall@{k} | Precision@{k} | Hit Rate@{k} | MRR@{k} | NDCG@{k} |" in report
    assert "| 1 |" in report and "| 3 |" in report
    assert "## Generation signals" not in report
    assert "Message" not in report


def test_retrieval_chunk_level_labels_and_document_id_labels(tmp_path) -> None:
    provider = CountingEmbeddingProvider()
    service = _service(tmp_path, provider)
    repo = InMemoryRepository()
    docs, _pending, by_filename = _seed(repo, provider)
    chunks = by_filename["retrieval.txt"]
    _write_dataset(
        tmp_path,
        "chunk-labels",
        [
            {
                "id": "q-chunk",
                "question": "How is the vector retrieval score computed?",
                "relevant_chunk_ids": [str(chunks[0].id)],
            }
        ],
    )
    _write_dataset(
        tmp_path,
        "doc-id-labels",
        [
            {
                "id": "q-doc",
                "question": "How is the vector retrieval score computed?",
                "relevant_document_ids": [str(docs["retrieval.txt"].id)],
            }
        ],
    )

    chunk_plan = service.plan_run(dataset="chunk-labels", k_values=[3], min_similarity=None)
    chunk_run = service.execute_run(repo, service.create_run(repo, chunk_plan).id, chunk_plan)
    chunk_entry = chunk_run.results["retrieval"]["per_query"][0]
    assert chunk_entry["label_mode"] == "chunk"
    assert chunk_entry["document_label_field"] is None
    assert chunk_entry["relevant"] == [str(chunks[0].id)]
    retrieved_ids = [hit["chunk_id"] for hit in chunk_entry["retrieved"]]
    assert chunks[0].id in [uuid.UUID(value) for value in retrieved_ids]
    assert chunk_entry["metrics"]["3"]["hit_rate"] == 1.0
    assert chunk_run.results["retrieval"]["label_modes"] == {"chunk": 1}

    doc_plan = service.plan_run(dataset="doc-id-labels", k_values=[3], min_similarity=None)
    doc_run = service.execute_run(repo, service.create_run(repo, doc_plan).id, doc_plan)
    doc_entry = doc_run.results["retrieval"]["per_query"][0]
    assert doc_entry["label_mode"] == "document"
    assert doc_entry["document_label_field"] == "document_id"
    assert doc_entry["relevant"] == [str(docs["retrieval.txt"].id)]
    retrieved_docs = [hit["document_id"] for hit in doc_entry["retrieved"]]
    assert str(docs["retrieval.txt"].id) in retrieved_docs
    assert doc_entry["metrics"]["3"]["hit_rate"] == 1.0


def test_both_mode_embeds_each_query_once_and_records_generation(tmp_path) -> None:
    provider = CountingEmbeddingProvider()
    llm = StaticLLMProvider("Grounded answer [1].")
    service = _service(tmp_path, provider, llm)
    _write_dataset(tmp_path, "mini", _doc_samples({}))
    repo = InMemoryRepository()
    _seed(repo, provider)
    provider.calls.clear()

    plan = service.plan_run(dataset="mini", evaluation_type="both", k_values=[1, 2])
    run = service.create_run(repo, plan)
    completed = service.execute_run(repo, run.id, plan)

    assert completed is not None and completed.status == "completed"
    assert len(provider.calls) == 3  # each query embedded exactly once for retrieval+generation
    assert len(llm.calls) == 3

    results = completed.results
    assert results["metrics_kind"] == {
        "retrieval": "deterministic",
        "generation_deterministic": "deterministic",
    }
    assert results["retrieval"] is not None
    generation = results["generation"]
    assert generation["deterministic"]["metrics_kind"] == "deterministic"
    deterministic = generation["deterministic"]
    assert deterministic["samples"] == 3
    assert deterministic["answered_samples"] == 3
    assert deterministic["abstained_samples"] == 0
    assert deterministic["abstention_rate"] == 0.0
    assert deterministic["llm_calls"] == 3
    assert deterministic["samples_with_invalid_citations"] == 0
    assert deterministic["invalid_citation_markers"] == 0
    assert deterministic["avg_citations_per_answer"] == 1.0
    assert deterministic["avg_total_latency_ms"] >= 0
    assert generation["ragas"]["evaluated"] is False
    assert generation["ragas"]["reason"] == "not_requested"

    per_query = generation["per_query"]
    assert [entry["id"] for entry in per_query] == ["q-arch", "q-retrieval", "q-cooking"]
    for entry in per_query:
        assert entry["answer"] == "Grounded answer [1]."
        assert entry["abstained"] is False
        assert entry["abstention_reason"] is None
        assert entry["expected_answer"]
        assert entry["invalid_citations"] == []
        assert [citation["source_number"] for citation in entry["citations"]] == [1]
        assert entry["sources"] and all("content" not in source for source in entry["sources"])
        assert all(source["score_type"] == "cosine_similarity" for source in entry["sources"])
        assert all("distance" in source for source in entry["sources"])
        assert entry["generation"]["provider"] == "stub"
        assert entry["generation"]["called"] is True
        assert entry["generation"]["prompt_tokens"] == 11
        assert entry["total_latency_ms"] >= 0

    assert "## Retrieval metrics (deterministic)" in completed.report_markdown
    assert "## Generation signals (deterministic)" in completed.report_markdown
    assert (
        "RAGAS metrics were not evaluated for this run (not_requested)."
        in completed.report_markdown
    )


def test_generation_only_signals_invalid_citations_abstention_and_zero_sources(tmp_path) -> None:
    provider = CountingEmbeddingProvider()
    llm = StaticLLMProvider("Grounded claim [1], fabricated [9] and [0].")
    service = _service(tmp_path, provider, llm)
    repo = InMemoryRepository()
    _seed(repo, provider)
    _write_dataset(
        tmp_path,
        "gen",
        [
            {
                "id": "q-answer",
                "question": "Which database does RAGForge use?",
                "expected_answer": "PostgreSQL with pgvector.",
                "relevant_document_filenames": ["architecture.txt"],
            },
            {
                "id": "q-missing-filter",
                "question": "Anything from a filtered-out document?",
                "expected_answer": "Unanswerable in this filter.",
                "relevant_document_filenames": ["architecture.txt"],
            },
        ],
    )

    plan = service.plan_run(dataset="gen", evaluation_type="generation", k_values=[2])
    run = service.create_run(repo, plan)
    completed = service.execute_run(repo, run.id, plan)
    results = completed.results
    assert results["retrieval"] is None
    assert results["metrics_kind"] == {"generation_deterministic": "deterministic"}
    per_query = results["generation"]["per_query"]
    answer_entry, filtered_entry = per_query

    assert answer_entry["answer"] == "Grounded claim [1], fabricated and."
    assert answer_entry["invalid_citations"] == [0, 9]
    assert answer_entry["abstained"] is False
    assert answer_entry["citations"][0]["source_number"] == 1
    assert [source["filename"] for source in answer_entry["sources"]]
    assert filtered_entry["expected_answer"] == "Unanswerable in this filter."

    deterministic = results["generation"]["deterministic"]
    assert deterministic["samples"] == 2
    assert deterministic["samples_with_invalid_citations"] == 2
    assert deterministic["invalid_citation_markers"] == 4
    assert deterministic["abstention_rate"] == 0.0

    # A filter matching no documents causes abstention without an LLM call.
    llm.calls.clear()
    empty_plan = service.plan_run(
        dataset="gen",
        evaluation_type="generation",
        filters=RetrievalFilters(filenames=["does-not-exist.txt"]),
    )
    empty_run = service.execute_run(repo, service.create_run(repo, empty_plan).id, empty_plan)
    empty_gen = empty_run.results["generation"]
    assert [entry["abstention_reason"] for entry in empty_gen["per_query"]] == [
        "no_relevant_sources",
        "no_relevant_sources",
    ]
    assert all(entry["generation"]["called"] is False for entry in empty_gen["per_query"])
    assert empty_gen["deterministic"]["llm_calls"] == 0
    assert empty_gen["deterministic"]["abstained_samples"] == 2
    assert empty_gen["deterministic"]["abstention_rate"] == 1.0
    assert empty_gen["deterministic"]["avg_citations_per_answer"] is None
    assert llm.calls == []


def test_generation_all_invalid_citations_and_missing_citations_fail_closed(tmp_path) -> None:
    provider = CountingEmbeddingProvider()
    repo = InMemoryRepository()
    _seed(repo, provider)
    _write_dataset(
        tmp_path,
        "gen",
        [
            {
                "id": "q1",
                "question": "Which database does RAGForge use?",
                "expected_answer": "PostgreSQL with pgvector.",
                "relevant_document_filenames": ["architecture.txt"],
            }
        ],
    )
    for text, expected_reason in (
        ("Fabricated only [7].", "no_valid_citations"),
        ("No marker at all.", "no_valid_citations"),
    ):
        llm = StaticLLMProvider(text)
        service = _service(tmp_path, provider, llm)
        plan = service.plan_run(dataset="gen", evaluation_type="generation", min_similarity=None)
        run = service.execute_run(repo, service.create_run(repo, plan).id, plan)
        entry = run.results["generation"]["per_query"][0]
        assert entry["abstained"] is True
        assert entry["abstention_reason"] == expected_reason
        assert entry["citations"] == []
        assert entry["generation"]["called"] is True
        deterministic = run.results["generation"]["deterministic"]
        assert deterministic["abstained_samples"] == 1
        assert deterministic["llm_calls"] == 1
        assert deterministic["avg_citations_per_answer"] is None


def test_ragas_metrics_are_separated_from_deterministic_signals(tmp_path) -> None:
    provider = CountingEmbeddingProvider()
    llm = StaticLLMProvider("Grounded answer [1].")
    captured_rows: list[list[dict]] = []

    def runner(rows, _llm, _embeddings):
        captured_rows.append(rows)
        return {
            "scores": {
                "faithfulness": 0.9,
                "answer_relevancy": 0.8,
                "llm_context_precision_with_reference": 0.7,
                "llm_context_recall": 0.6,
                "factual_correctness": 0.5,
            },
            "per_sample": [
                {
                    "sample_id": sample_id,
                    "faithfulness": 0.9,
                    "answer_relevancy": 0.8,
                    "llm_context_precision_with_reference": 0.7,
                    "llm_context_recall": 0.6,
                    "factual_correctness": 0.5,
                }
                for sample_id in ("q-arch", "q-retrieval")
            ],
        }

    adapter = RagasAdapter(runner=runner)
    service = _service(tmp_path, provider, llm, ragas_adapter=adapter)
    repo = InMemoryRepository()
    _seed(repo, provider)
    _write_dataset(tmp_path, "gen", _doc_samples({})[:2])

    plan = service.plan_run(
        dataset="gen",
        evaluation_type="both",
        k_values=[1, 3],
        use_ragas=True,
        filters=RetrievalFilters(filenames=["architecture.txt", "retrieval.txt"]),
    )
    run = service.create_run(repo, plan)
    assert run.config["ragas"]["requested"] is True
    assert run.config["ragas"]["adapter"] == "ragas"
    assert run.config["ragas"]["transport"] == "injected_runner"
    assert run.config["ragas"]["evaluator_llm"] is None
    assert "ragas_version" in run.config["ragas"]
    completed = service.execute_run(repo, run.id, plan)

    assert completed is not None and completed.status == "completed"
    results = completed.results
    assert results["metrics_kind"] == {
        "retrieval": "deterministic",
        "generation_deterministic": "deterministic",
        "generation_ragas": "llm_judged",
    }
    generation = results["generation"]
    assert generation["deterministic"]["metrics_kind"] == "deterministic"
    ragas = generation["ragas"]
    assert ragas["evaluated"] is True
    assert ragas["metrics_kind"] == "llm_judged"
    assert ragas["adapter"] == "ragas"
    assert ragas["provenance"]["transport"] == "injected_runner"
    assert ragas["skipped_sample_ids"] == []
    assert ragas["skipped_count"] == 0
    assert ragas["metric_names"] == [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "answer_correctness",
    ]
    assert ragas["scores"] == {
        "faithfulness": 0.9,
        "answer_relevancy": 0.8,
        "context_precision": 0.7,
        "context_recall": 0.6,
        "answer_correctness": 0.5,
    }
    assert [row["sample_id"] for row in ragas["per_sample"]] == ["q-arch", "q-retrieval"]
    assert "not deterministic" in ragas["notes"]
    # Deterministic per-query data does not include RAGAS judge outputs.
    assert all("faithfulness" not in entry for entry in generation["per_query"])

    assert len(captured_rows) == 1 and len(captured_rows[0]) == 2
    for row, sample in zip(
        captured_rows[0],
        [
            {
                "question": "Which database and vector extension does RAGForge use?",
                "expected": "PostgreSQL with the pgvector extension.",
            },
            {
                "question": "How is the vector retrieval score computed?",
                "expected": "Cosine similarity computed as one minus distance.",
            },
        ],
        strict=True,
    ):
        assert row["user_input"] == sample["question"]
        assert row["response"] == "Grounded answer [1]."
        assert row["reference"] == sample["expected"]
        assert row["retrieved_contexts"]
        assert all(isinstance(context, str) and context for context in row["retrieved_contexts"])

    report = completed.report_markdown
    assert "### RAGAS metrics (LLM-judged)" in report
    assert "Metric kind: **llm_judged**" in report
    assert "**RAGAS judge:**" in report
    assert "adapter=ragas" in report
    assert "transport=injected_runner" in report
    assert "Evaluator provenance: adapter=ragas, transport=injected_runner" in report
    assert "evaluator_llm=not recorded" in report
    assert "| faithfulness | 0.9000 |" in report
    assert "| answer_correctness | 0.5000 |" in report


def test_run_failure_records_safe_error_without_leaking_details(tmp_path) -> None:
    repo = InMemoryRepository()
    _write_dataset(tmp_path, "mini", _doc_samples({}))
    provider = CountingEmbeddingProvider()
    _seed(repo, provider)

    domain_error = ProviderError("Embedding provider failed after retries")
    failing = CountingEmbeddingProvider(error=domain_error)
    service = _service(tmp_path, failing)
    plan = service.plan_run(dataset="mini")
    run = service.create_run(repo, plan)
    failed = service.execute_run(repo, run.id, plan)

    assert failed is not None
    assert failed.status == "failed"
    assert failed.results is None
    assert failed.report_markdown is None
    assert failed.error_message == "Embedding provider failed after retries"
    assert failed.completed_at is not None

    secret = "password=supersecret D:\\private\\secrets.py"
    crashing = CountingEmbeddingProvider(error=RuntimeError(secret))
    service = _service(tmp_path, crashing)
    plan = service.plan_run(dataset="mini")
    run = service.create_run(repo, plan)
    crashed = service.execute_run(repo, run.id, plan)
    assert crashed.status == "failed"
    assert crashed.results is None
    assert crashed.report_markdown is None
    assert crashed.error_message == "Evaluation failed due to an internal error"
    assert "supersecret" not in json.dumps(
        {
            "config": crashed.config,
            "results": crashed.results,
            "report": crashed.report_markdown,
            "error": crashed.error_message,
        }
    )
    assert "D:\\private" not in (crashed.error_message or "")


def test_missing_run_lookups(tmp_path) -> None:
    provider = CountingEmbeddingProvider()
    service = _service(tmp_path, provider)
    repo = InMemoryRepository()
    missing = uuid.uuid4()
    with pytest.raises(NotFoundError):
        service.get_run(repo, missing)

    _write_dataset(tmp_path, "mini", _doc_samples({}))
    plan = service.plan_run(dataset="mini")
    assert service.execute_run(repo, missing, plan) is None
    assert repo.get_evaluation_run(missing) is None


def test_report_renderer_is_concise_and_escapes_untrusted_text(tmp_path) -> None:
    provider = CountingEmbeddingProvider()
    service = _service(tmp_path, provider)
    _write_dataset(
        tmp_path,
        "escape",
        [
            {
                "id": "q|1",
                "question": "Q?",
                "relevant_document_filenames": ["a.txt"],
            }
        ],
    )
    repo = InMemoryRepository()
    _seed(repo, provider)
    plan = service.plan_run(dataset="escape", k_values=[1])
    run = service.create_run(repo, plan)
    completed = service.execute_run(repo, run.id, plan)
    results = completed.results
    results["generation"] = {
        "deterministic": {
            "samples": 1,
            "abstained_samples": 0,
            "abstention_rate": 0.0,
            "llm_calls": 0,
            "samples_with_invalid_citations": 0,
            "invalid_citation_markers": 0,
            "avg_citations_per_answer": None,
            "avg_total_latency_ms": 0.0,
        },
        "ragas": {"evaluated": True, "scores": {"faithfulness": 0.5, "bad|name\nline": 0.1}},
    }
    report = render_report_markdown(
        run_id=str(uuid.uuid4()),
        status="completed",
        dataset_name="escape|name\n",
        dataset_version="v1\n## Injected",
        config={"evaluation_type": "both", "retrieval": {"embedding_provider": "openai"}},
        results=results,
    )
    assert "\n## Injected" not in report
    assert "**Dataset:** escape\\|name (version v1 ## Injected)" in report
    assert "bad\\|name line" in report
    assert "| 1 |" in report
    assert "Run ID" in report
    # A generated markdown report stays compact.
    assert len(report.splitlines()) < 80


def test_report_marks_fake_provider_runs_as_smoke_baseline() -> None:
    report = render_report_markdown(
        run_id="run-1",
        status="completed",
        dataset_name="mini",
        dataset_version="1.0.0",
        config={
            "evaluation_type": "both",
            "retrieval": {"embedding_provider": "fake", "embedding_model": "fake-hash-v1"},
            "generation": {"provider": "fake", "model": "fake-grounded-v1"},
            "ragas": {"requested": False},
        },
        results={
            "dataset": {"sample_count": 1},
            "total_latency_ms": 1.0,
            "retrieval": {
                "k_values": [1],
                "aggregate": {"1": {}},
                "label_modes": {"document": 1},
            },
            "generation": {
                "deterministic": {"samples": 1},
                "ragas": {"evaluated": False, "reason": "not_requested"},
            },
        },
    )
    assert "used the deterministic fake embedding and generation provider(s)" in report
    assert "not a claim about semantic retrieval or answer quality" in report
    assert "RAGAS metrics were not evaluated for this run (not_requested)." in report


def test_default_k_values_are_clamped_to_retrieval_max_top_k(tmp_path) -> None:
    provider = CountingEmbeddingProvider()
    service = _service(
        tmp_path,
        provider,
        settings=_settings(retrieval_max_top_k=3),
    )
    _write_dataset(tmp_path, "mini", _doc_samples({}))
    plan = service.plan_run(dataset="mini")
    assert plan.k_values == (1, 3)
    assert plan.fetch_k == 3
    plan_one = _service(
        tmp_path, provider, settings=_settings(retrieval_top_k=1, retrieval_max_top_k=1)
    ).plan_run(dataset="mini")
    assert plan_one.k_values == (1,)


def test_ragas_failure_preserves_deterministic_results_and_fails_safely(tmp_path) -> None:
    provider = CountingEmbeddingProvider()
    llm = StaticLLMProvider("Grounded answer [1].")

    def failing_runner(rows, _llm, _embeddings):
        raise RuntimeError("secret judge key sk-abcdefghijklmnop at C:\\private\\judge.py")

    adapter = RagasAdapter(runner=failing_runner)
    service = _service(tmp_path, provider, llm, ragas_adapter=adapter)
    repo = InMemoryRepository()
    _seed(repo, provider)
    _write_dataset(tmp_path, "gen", _doc_samples({})[:2])
    plan = service.plan_run(
        dataset="gen",
        evaluation_type="both",
        k_values=[1],
        use_ragas=True,
        filters=RetrievalFilters(filenames=["architecture.txt", "retrieval.txt"]),
    )
    run = service.create_run(repo, plan)
    failed = service.execute_run(repo, run.id, plan)

    assert failed is not None
    assert failed.status == "failed"
    assert failed.error_message == "RAGAS evaluation failed"
    assert failed.completed_at is not None
    assert failed.results is not None
    assert failed.report_markdown is not None
    results = failed.results
    assert results["metrics_kind"] == {
        "retrieval": "deterministic",
        "generation_deterministic": "deterministic",
    }
    assert results["retrieval"]["aggregate"]["1"]["hit_rate"]["mean"] == 1.0
    assert results["generation"]["deterministic"]["samples"] == 2
    ragas = results["generation"]["ragas"]
    assert ragas["evaluated"] is False
    assert ragas["reason"] == "ragas_failed"
    assert ragas["error"] == "RAGAS evaluation failed"
    assert "Failed" not in json.dumps(
        {"results": results, "report": failed.report_markdown, "error": failed.error_message}
    )
    assert "sk-abcdefghijklmnop" not in json.dumps(
        {"results": results, "report": failed.report_markdown, "error": failed.error_message}
    )
    assert "C:\\private" not in failed.report_markdown
    assert "## Retrieval metrics (deterministic)" in failed.report_markdown
    assert "RAGAS metrics were not evaluated for this run (ragas_failed)." in failed.report_markdown


def test_ragas_skips_samples_without_retrieved_contexts(tmp_path) -> None:
    provider = CountingEmbeddingProvider()
    llm = StaticLLMProvider("Grounded answer [1].")

    def must_not_run(rows, _llm, _embeddings):
        raise AssertionError("RAGAS should not be called without retrieved contexts")

    adapter = RagasAdapter(runner=must_not_run)
    service = _service(tmp_path, provider, llm, ragas_adapter=adapter)
    repo = InMemoryRepository()
    _seed(repo, provider)
    _write_dataset(tmp_path, "gen", _doc_samples({})[:2])
    plan = service.plan_run(
        dataset="gen",
        evaluation_type="generation",
        k_values=[1],
        use_ragas=True,
        filters=RetrievalFilters(filenames=["does-not-exist.txt"]),
    )
    run = service.create_run(repo, plan)
    completed = service.execute_run(repo, run.id, plan)

    assert completed is not None
    assert completed.status == "completed"
    assert completed.error_message is None
    results = completed.results
    assert results is not None
    assert "generation_ragas" not in results["metrics_kind"]
    assert results["generation"]["deterministic"]["samples"] == 2
    assert results["generation"]["deterministic"]["abstained_samples"] == 2
    assert results["generation"]["deterministic"]["llm_calls"] == 0
    ragas = results["generation"]["ragas"]
    assert ragas["evaluated"] is False
    assert ragas["reason"] == "no_samples_with_retrieved_contexts"
    assert ragas["skipped_sample_ids"] == ["q-arch", "q-retrieval"]
    assert ragas["skipped_count"] == 2
    assert "RAGAS metrics were not evaluated for this run" in completed.report_markdown
    assert "(no_samples_with_retrieved_contexts)" in completed.report_markdown


def test_ragas_partial_skip_preserves_evaluated_rows_and_reports_skip(tmp_path) -> None:
    provider = CountingEmbeddingProvider()
    llm = StaticLLMProvider("Grounded answer [1].")
    captured: list[list[dict]] = []

    def runner(rows, _llm, _embeddings):
        captured.append(rows)
        return {
            "scores": {"faithfulness": 0.8},
            "per_sample": [{"sample_id": "q-match", "faithfulness": 0.8}],
        }

    adapter = RagasAdapter(runner=runner)
    service = _service(tmp_path, provider, llm, ragas_adapter=adapter)
    repo = InMemoryRepository()
    _seed(repo, provider)
    _write_dataset(
        tmp_path,
        "partial",
        [
            {
                "id": "q-match",
                "question": "RAGForge PostgreSQL pgvector extension vectors",
                "expected_answer": "PostgreSQL with the pgvector extension.",
                "relevant_document_filenames": ["architecture.txt"],
            },
            {
                "id": "q-none",
                "question": "What goes into banana bread?",
                "expected_answer": "Bananas, cinnamon, flour, and sugar.",
                "relevant_document_filenames": ["cooking.txt"],
            },
        ],
    )
    plan = service.plan_run(
        dataset="partial",
        evaluation_type="generation",
        k_values=[1],
        min_similarity=0.3,
        use_ragas=True,
        filters=RetrievalFilters(filenames=["architecture.txt"]),
    )
    run = service.create_run(repo, plan)
    completed = service.execute_run(repo, run.id, plan)

    assert completed is not None
    assert completed.status == "completed"
    assert len(captured) == 1
    assert len(captured[0]) == 1
    assert captured[0][0]["user_input"] == "RAGForge PostgreSQL pgvector extension vectors"
    results = completed.results
    assert results is not None
    deterministic = results["generation"]["deterministic"]
    assert deterministic["samples"] == 2
    assert deterministic["answered_samples"] == 1
    assert deterministic["abstained_samples"] == 1
    assert deterministic["llm_calls"] == 1
    assert results["metrics_kind"]["generation_ragas"] == "llm_judged"
    ragas = results["generation"]["ragas"]
    assert ragas["evaluated"] is True
    assert ragas["skipped_sample_ids"] == ["q-none"]
    assert ragas["skipped_count"] == 1
    assert [row["sample_id"] for row in ragas["per_sample"]] == ["q-match"]
    assert ragas["scores"]["faithfulness"] == 0.8
    assert "Samples without retrieved contexts were skipped (1)." in ragas["notes"]
    assert "Samples skipped for RAGAS (no retrieved contexts): 1." in completed.report_markdown


def test_execute_run_does_not_overwrite_terminal_run(tmp_path) -> None:
    provider = CountingEmbeddingProvider()
    service = _service(tmp_path, provider)
    repo = InMemoryRepository()
    _seed(repo, provider)
    _write_dataset(tmp_path, "mini", _doc_samples({}))
    plan = service.plan_run(dataset="mini", k_values=[1])
    run = service.create_run(repo, plan)
    first = service.execute_run(repo, run.id, plan)
    assert first is not None and first.status == "completed"
    again = service.execute_run(repo, run.id, plan)
    assert again is not None
    assert again.status == "completed"
    assert again.completed_at == first.completed_at
    assert again.results == first.results
    assert again.report_markdown == first.report_markdown

    failed_run = service.create_run(repo, plan)
    repo.update_evaluation_run(
        failed_run.id,
        status="failed",
        results={"partial": True},
        error_message="original failure",
        completed_at=first.completed_at,
    )
    preserved = service.execute_run(repo, failed_run.id, plan)
    assert preserved is not None
    assert preserved.status == "failed"
    assert preserved.error_message == "original failure"
    assert preserved.results == {"partial": True}
    assert preserved.completed_at == first.completed_at
