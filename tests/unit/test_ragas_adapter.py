from __future__ import annotations

import pytest

from ragforge.core.errors import AppValidationError, EvaluationError
from ragforge.evaluation.ragas_adapter import (
    RagasAdapter,
    RagasSample,
    _frame_to_per_sample,
    ragas_available,
)


def _sample(sample_id: str = "q1") -> RagasSample:
    return RagasSample(
        sample_id=sample_id,
        user_input="Which database is used?",
        response="PostgreSQL with pgvector [1].",
        retrieved_contexts=("RAGForge uses PostgreSQL and pgvector.",),
        reference="PostgreSQL with pgvector.",
    )


class _FakeFrame:
    def __init__(self, columns: list[str], rows: list[dict[str, object]]) -> None:
        self.columns = columns
        self._rows = rows

    def iterrows(self):
        yield from enumerate(self._rows)


def test_default_frame_conversion_emits_only_canonical_metrics() -> None:
    frame = _FakeFrame(
        columns=[
            "user_input",
            "sample_id",
            "case_id",
            "faithfulness",
            "llm_context_precision_with_reference",
            "unknown_note",
        ],
        rows=[
            {
                "user_input": "Which database?",
                "sample_id": "q1",
                "case_id": "case-1",
                "faithfulness": 0.8,
                "llm_context_precision_with_reference": 0.6,
                "unknown_note": "ignored",
            }
        ],
    )
    assert _frame_to_per_sample(frame) == [{"faithfulness": 0.8, "context_precision": 0.6}]


def test_ragas_availability_helper_returns_bool() -> None:
    assert isinstance(ragas_available(), bool)


def test_adapter_without_runner_or_wrappers_is_unavailable() -> None:
    adapter = RagasAdapter()
    assert adapter.is_available is False
    with pytest.raises(AppValidationError, match="RAGAS evaluation is unavailable"):
        adapter.evaluate([_sample()])


def test_adapter_with_wrappers_but_no_runner_requires_installed_ragas() -> None:
    adapter = RagasAdapter(evaluator_llm=object(), evaluator_embeddings=object())
    assert adapter.is_available is ragas_available()


def test_injected_runner_receives_expected_rows_and_returns_separated_metrics() -> None:
    captured: dict[str, object] = {}

    def runner(rows, llm, embeddings):
        captured["rows"] = rows
        captured["llm"] = llm
        captured["embeddings"] = embeddings
        return {
            "metric_names": [
                "faithfulness",
                "response_relevancy",
                "llm_context_precision_with_reference",
                "llm_context_recall",
                "factual_correctness",
            ],
            "scores": {
                "faithfulness": 0.9,
                "response_relevancy": 0.8,
                "llm_context_precision_with_reference": 1.0,
                "llm_context_recall": 0.75,
                "factual_correctness": 0.5,
            },
            "per_sample": [
                {
                    "sample_id": "q1",
                    "faithfulness": 0.9,
                    "response_relevancy": 0.8,
                    "llm_context_precision_with_reference": 1.0,
                    "llm_context_recall": 0.75,
                    "factual_correctness": 0.5,
                }
            ],
        }

    llm_marker = object()
    embeddings_marker = object()
    adapter = RagasAdapter(
        evaluator_llm=llm_marker, evaluator_embeddings=embeddings_marker, runner=runner
    )
    assert adapter.is_available is True

    outcome = adapter.evaluate([_sample()])

    assert captured == {
        "rows": [
            {
                "user_input": "Which database is used?",
                "response": "PostgreSQL with pgvector [1].",
                "retrieved_contexts": ["RAGForge uses PostgreSQL and pgvector."],
                "reference": "PostgreSQL with pgvector.",
            }
        ],
        "llm": llm_marker,
        "embeddings": embeddings_marker,
    }
    assert outcome.metrics_kind == "llm_judged"
    assert outcome.adapter == "ragas"
    assert outcome.metric_names == (
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "answer_correctness",
    )
    assert outcome.scores == {
        "faithfulness": 0.9,
        "answer_relevancy": 0.8,
        "context_precision": 1.0,
        "context_recall": 0.75,
        "answer_correctness": 0.5,
    }
    assert outcome.per_sample == (
        {
            "sample_id": "q1",
            "faithfulness": 0.9,
            "answer_relevancy": 0.8,
            "context_precision": 1.0,
            "context_recall": 0.75,
            "answer_correctness": 0.5,
        },
    )


def test_parameterized_metric_names_are_normalized_and_missing_means_filled() -> None:
    def runner(rows, llm, embeddings):
        return {
            "scores": {"factual_correctness(mode=f1)": 0.25, "faithfulness": None},
            "per_sample": [
                {"faithfulness": 1.0, "factual_correctness(mode=f1)": 0.5},
            ],
        }

    adapter = RagasAdapter(runner=runner)
    outcome = adapter.evaluate([_sample("q1")])

    assert outcome.metric_names == ("answer_correctness", "faithfulness")
    assert outcome.scores == {"answer_correctness": 0.25, "faithfulness": 1.0}
    assert outcome.per_sample == (
        {"sample_id": "q1", "answer_correctness": 0.5, "faithfulness": 1.0},
    )


def test_per_sample_ids_fall_back_to_dataset_order_and_missing_entries_are_tolerated() -> None:
    def runner(rows, llm, embeddings):
        return {"scores": {"faithfulness": 0.5}, "per_sample": [{"faithfulness": 0.5}]}

    adapter = RagasAdapter(runner=runner)
    outcome = adapter.evaluate([_sample("alpha")])
    assert outcome.per_sample == ({"sample_id": "alpha", "faithfulness": 0.5},)

    def no_per_sample(rows, llm, embeddings):
        return {"scores": {"faithfulness": 0.4}}

    outcome = RagasAdapter(runner=no_per_sample).evaluate([_sample("alpha")])
    assert outcome.per_sample == ()
    assert outcome.scores == {"faithfulness": 0.4}


def test_non_numeric_and_non_finite_scores_become_none() -> None:
    def runner(rows, llm, embeddings):
        return {
            "scores": {"faithfulness": float("nan"), "context_recall": "bad"},
        }

    outcome = RagasAdapter(runner=runner).evaluate([_sample()])
    assert outcome.scores == {"faithfulness": None, "context_recall": None}


@pytest.mark.parametrize(
    "raw",
    [
        None,
        [],
        {},
        {"scores": []},
        {"scores": {"Bad!Metric": 1.0}},
        {"metric_names": "faithfulness", "scores": {"faithfulness": 1.0}},
        {"scores": {"faithfulness": 1.0}, "per_sample": "nope"},
        {"scores": {"faithfulness": 1.0}, "per_sample": [1, 2]},
        {"scores": {"faithfulness": 1.0}, "per_sample": [{"sample_id": "q1"}, {"sample_id": "q2"}]},
        {"metric_names": [], "scores": {"faithfulness": 1.0}},
    ],
)
def test_malformed_runner_results_raise_evaluation_errors(raw) -> None:
    adapter = RagasAdapter(runner=lambda rows, llm, embeddings: raw)
    with pytest.raises(EvaluationError):
        adapter.evaluate([_sample("q1")])


def test_non_metric_per_sample_columns_are_ignored() -> None:
    def runner(rows, llm, embeddings):
        return {
            "scores": {"faithfulness": 0.5},
            "per_sample": [
                {
                    "sample_id": "q1",
                    "faithfulness": 0.5,
                    "user_input": "Which database is used?",
                    "weird column!": "ignored",
                }
            ],
        }

    outcome = RagasAdapter(runner=runner).evaluate([_sample("q1")])
    assert outcome.metric_names == ("faithfulness",)
    assert outcome.per_sample == ({"sample_id": "q1", "faithfulness": 0.5},)


def test_explicit_unknown_sample_ids_are_rejected() -> None:
    def runner(rows, llm, embeddings):
        return {
            "scores": {"faithfulness": 0.5},
            "per_sample": [{"sample_id": "not-in-dataset", "faithfulness": 0.5}],
        }

    with pytest.raises(EvaluationError, match="unknown sample id"):
        RagasAdapter(runner=runner).evaluate([_sample("q1")])


def test_duplicate_sample_ids_are_rejected() -> None:
    def runner(rows, llm, embeddings):
        return {
            "scores": {"faithfulness": 0.5},
            "per_sample": [
                {"sample_id": "q1", "faithfulness": 0.5},
                {"sample_id": "q1", "faithfulness": 0.5},
            ],
        }

    with pytest.raises(EvaluationError, match="duplicate sample ids"):
        RagasAdapter(runner=runner).evaluate([_sample("q1"), _sample("q2")])


def test_mixed_presence_of_sample_id_is_rejected() -> None:
    def runner(rows, llm, embeddings):
        return {
            "scores": {"faithfulness": 0.5},
            "per_sample": [
                {"sample_id": "q1", "faithfulness": 0.5},
                {"faithfulness": 0.5},
            ],
        }

    with pytest.raises(EvaluationError, match="either all include sample_id or none"):
        RagasAdapter(runner=runner).evaluate([_sample("q1"), _sample("q2")])


def test_explicit_sample_ids_map_rows_regardless_of_order() -> None:
    def runner(rows, llm, embeddings):
        return {
            "scores": {"faithfulness": 0.5},
            "per_sample": [
                {"sample_id": "q2", "faithfulness": 0.2},
                {"sample_id": "q1", "faithfulness": 0.8},
            ],
        }

    outcome = RagasAdapter(runner=runner).evaluate([_sample("q1"), _sample("q2")])
    assert outcome.per_sample == (
        {"sample_id": "q2", "faithfulness": 0.2},
        {"sample_id": "q1", "faithfulness": 0.8},
    )


def test_provenance_records_transport_and_evaluator_identity() -> None:
    class Judge:
        model = "judge-model-1"

    adapter = RagasAdapter(
        evaluator_llm=Judge(),
        runner=lambda rows, llm, embeddings: {"scores": {"faithfulness": 1.0}},
    )
    provenance = adapter.provenance()
    assert provenance["adapter"] == "ragas"
    assert provenance["transport"] == "injected_runner"
    assert provenance["evaluator_llm"] == "judge-model-1"
    assert provenance["evaluator_embeddings"] is None
    assert "ragas_version" in provenance


def test_runner_exceptions_are_wrapped_without_leaking_details() -> None:
    def failing(rows, llm, embeddings):
        raise RuntimeError("secret judge key sk-123 at C:\\private\\judge.py")

    adapter = RagasAdapter(runner=failing)
    with pytest.raises(EvaluationError) as excinfo:
        adapter.evaluate([_sample()])
    assert str(excinfo.value) == "RAGAS evaluation failed"
    assert "sk-123" not in str(excinfo.value)
    assert excinfo.value.status_code == 422
    assert excinfo.value.code == "evaluation_failed"


def test_domain_errors_from_runner_are_preserved() -> None:
    def failing(rows, llm, embeddings):
        raise AppValidationError("domain problem")

    adapter = RagasAdapter(runner=failing)
    with pytest.raises(AppValidationError, match="domain problem"):
        adapter.evaluate([_sample()])


def test_empty_samples_rejected_before_runner_call() -> None:
    called = False

    def runner(rows, llm, embeddings):
        nonlocal called
        called = True
        return {"scores": {"faithfulness": 1.0}}

    adapter = RagasAdapter(runner=runner)
    with pytest.raises(AppValidationError, match="at least one sample"):
        adapter.evaluate([])
    assert called is False
