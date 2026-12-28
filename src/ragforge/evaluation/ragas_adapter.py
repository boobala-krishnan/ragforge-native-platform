"""Optional RAGAS adapter for LLM-judged generation metrics.

RAGAS is an optional dependency (the ``ragas`` extra). Core RAGForge imports and
deterministic evaluation never depend on it. The adapter is only invoked when a
generation evaluation explicitly requests LLM-judged metrics and an adapter is
configured with evaluator wrappers.

Live RAGAS execution requires:

- the optional ``ragas`` extra installed (``uv sync --extra ragas``);
- an evaluator LLM and embeddings implementation accepted by the installed
  RAGAS version (for the legacy ``evaluate()`` API, wrappers such as
  ``LangchainLLMWrapper`` / LangChain embeddings);
- network access and credentials for that judge model.

The default runner targets the RAGAS legacy ``evaluate(dataset, metrics, llm,
embeddings)`` interface documented for RAGAS 0.2–0.4. Live RAGAS was NOT
installed or executed while building this adapter in the current environment;
unit tests exercise the adapter through an injected runner. Always verify
against the installed RAGAS version before relying on live scores, and keep
these LLM-judged metrics separate from deterministic metrics in reports.
"""

from __future__ import annotations

import importlib.util
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ragforge.core.errors import AppValidationError, EvaluationError, RAGForgeError

_METRIC_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_ROW_METADATA_KEYS = {"user_input", "response", "retrieved_contexts", "reference"}
_CANONICAL_METRICS = {
    "faithfulness": "faithfulness",
    "response_relevancy": "answer_relevancy",
    "answer_relevancy": "answer_relevancy",
    "llm_context_precision_with_reference": "context_precision",
    "context_precision": "context_precision",
    "llm_context_recall": "context_recall",
    "context_recall": "context_recall",
    "factual_correctness": "answer_correctness",
    "answer_correctness": "answer_correctness",
}
_RAGAS_METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "answer_correctness",
)
Runner = Callable[[list[dict[str, Any]], Any, Any], Mapping[str, Any]]


@dataclass(frozen=True, slots=True)
class RagasSample:
    sample_id: str
    user_input: str
    response: str
    retrieved_contexts: tuple[str, ...]
    reference: str


@dataclass(frozen=True, slots=True)
class RagasOutcome:
    metric_names: tuple[str, ...]
    scores: dict[str, float | None]
    per_sample: tuple[dict[str, Any], ...]
    metrics_kind: str = "llm_judged"
    adapter: str = "ragas"


def ragas_available() -> bool:
    """Return True when the optional ``ragas`` package is importable."""
    try:
        return importlib.util.find_spec("ragas") is not None
    except (ImportError, ValueError):
        return False


def _coerce_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _canonical_metric(name: str) -> str:
    lowered = name.strip().lower()
    base = re.split(r"[(\[:\s]", lowered, maxsplit=1)[0]
    canonical = _CANONICAL_METRICS.get(lowered) or _CANONICAL_METRICS.get(base, base)
    if not _METRIC_KEY_RE.fullmatch(canonical):
        raise EvaluationError("RAGAS returned an unsupported metric name")
    return canonical


def _normalize_result(
    raw: Any, *, sample_ids: Sequence[str]
) -> tuple[tuple[str, ...], dict[str, float | None], list[dict[str, Any]]]:
    if not isinstance(raw, Mapping):
        raise EvaluationError("RAGAS evaluation returned an unsupported result")
    raw_scores = raw.get("scores")
    if not isinstance(raw_scores, Mapping):
        raise EvaluationError("RAGAS evaluation result is missing metric scores")
    scores: dict[str, float | None] = {}
    for name, value in raw_scores.items():
        canonical = _canonical_metric(str(name))
        scores[canonical] = _coerce_number(value)
    if not scores:
        raise EvaluationError("RAGAS evaluation returned no metric scores")

    raw_names = raw.get("metric_names")
    if raw_names is not None:
        if not isinstance(raw_names, Sequence) or isinstance(raw_names, str | bytes):
            raise EvaluationError("RAGAS metric_names must be a list of metric keys")
        metric_names = tuple(_canonical_metric(str(name)) for name in raw_names)
    else:
        metric_names = tuple(scores.keys())
    if not metric_names:
        raise EvaluationError("RAGAS evaluation returned no metric names")
    scores = {name: scores.get(name) for name in metric_names}

    raw_per_sample = raw.get("per_sample", [])
    if raw_per_sample is None:
        raw_per_sample = []
    if not isinstance(raw_per_sample, Sequence) or isinstance(raw_per_sample, str | bytes):
        raise EvaluationError("RAGAS per_sample results must be a list")
    expected_ids = list(sample_ids)
    expected_id_set = set(expected_ids)
    if any(not isinstance(row, Mapping) for row in raw_per_sample):
        raise EvaluationError("RAGAS per-sample result must be an object")
    rows_with_ids = ["sample_id" in row for row in raw_per_sample]
    if any(rows_with_ids) and not all(rows_with_ids):
        raise EvaluationError("RAGAS per-sample results must either all include sample_id or none")
    explicit_ids = bool(raw_per_sample) and all(rows_with_ids)
    seen_ids: set[str] = set()
    per_sample: list[dict[str, Any]] = []
    for position, row in enumerate(raw_per_sample):
        if explicit_ids:
            raw_sample_id = row.get("sample_id")
            if not isinstance(raw_sample_id, str) or not raw_sample_id:
                raise EvaluationError("RAGAS per-sample result has an invalid sample id")
            sample_id = raw_sample_id
            if sample_id not in expected_id_set:
                raise EvaluationError("RAGAS per-sample result references an unknown sample id")
            if sample_id in seen_ids:
                raise EvaluationError("RAGAS per-sample results contain duplicate sample ids")
            seen_ids.add(sample_id)
        else:
            if position >= len(expected_ids):
                raise EvaluationError("RAGAS per-sample result has no matching sample id")
            sample_id = expected_ids[position]
        row_values: dict[str, Any] = {}
        for raw_key, raw_value in row.items():
            raw_name = str(raw_key)
            if raw_name == "sample_id":
                continue
            try:
                canonical_key = _canonical_metric(raw_name)
            except EvaluationError:
                # Ignore non-metric columns (e.g. runner metadata) in per-sample rows.
                continue
            if canonical_key in metric_names:
                row_values.setdefault(canonical_key, raw_value)
        entry: dict[str, Any] = {"sample_id": sample_id}
        for name in metric_names:
            entry[name] = _coerce_number(row_values.get(name))
        per_sample.append(entry)
    if per_sample and len(per_sample) != len(sample_ids):
        raise EvaluationError("RAGAS per-sample result count does not match the dataset")

    # Fill any missing aggregate score from per-sample scores when possible.
    for name in metric_names:
        if scores.get(name) is None and per_sample:
            values = [row[name] for row in per_sample if row.get(name) is not None]
            if values:
                scores[name] = round(sum(values) / len(values), 6)
    return metric_names, scores, per_sample


def _canonical_name(value: Any) -> str:
    name = getattr(value, "name", None)
    return str(name) if isinstance(name, str) else str(value)


def _frame_to_per_sample(frame: Any) -> list[dict[str, Any]]:
    """Extract only canonical metric columns from a RAGAS DataFrame result.

    Non-metric and ID-like columns (for example ``sample_id`` or
    ``user_input``) are ignored so the default live runner never emits an
    unexpected ID column that ``_normalize_result`` would treat as explicit
    sample IDs. Mapping remains positional for this legacy path.
    """
    columns: list[tuple[Any, str]] = []
    for column in frame.columns:
        raw_name = _canonical_name(column)
        if raw_name in _ROW_METADATA_KEYS or raw_name.strip().lower() == "sample_id":
            continue
        try:
            canonical = _canonical_metric(raw_name)
        except EvaluationError:
            continue
        if canonical not in _RAGAS_METRIC_NAMES:
            continue
        columns.append((column, canonical))
    per_sample: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        entry: dict[str, Any] = {}
        for column, canonical in columns:
            entry[canonical] = _coerce_number(row[column])
        per_sample.append(entry)
    return per_sample


def _evaluator_identity(evaluator: Any) -> str | None:
    """Best-effort, exception-safe identity string for an evaluator wrapper."""
    if evaluator is None:
        return None
    for attribute in ("model", "model_name", "name"):
        try:
            value = getattr(evaluator, attribute, None)
        except Exception:  # noqa: BLE001 - arbitrary third-party wrapper properties
            continue
        if isinstance(value, str) and value.strip():
            return value.strip()[:128]
    return type(evaluator).__name__[:128]


def _ragas_package_version() -> str | None:
    if not ragas_available():
        return None
    try:
        from importlib.metadata import version

        return version("ragas")[:64]
    except Exception:  # noqa: BLE001 - metadata can be missing in editable/odd installs
        return None


def _run_default_ragas(
    rows: list[dict[str, Any]],
    *,
    evaluator_llm: Any,
    evaluator_embeddings: Any,
) -> Mapping[str, Any]:
    """Call the optional RAGAS legacy ``evaluate()`` API.

    This code path requires the optional extra and live evaluator wrappers. It
    is intentionally isolated and lazily imported.
    """
    try:
        from ragas import EvaluationDataset, evaluate
        from ragas.metrics import (
            FactualCorrectness,
            Faithfulness,
            LLMContextPrecisionWithReference,
            LLMContextRecall,
        )
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise EvaluationError("RAGAS is not installed; install the optional 'ragas' extra") from exc

    try:  # pragma: no cover - depends on installed RAGAS version
        from ragas.metrics import ResponseRelevancy as relevancy_cls
    except ImportError:  # pragma: no cover - depends on installed RAGAS version
        try:
            from ragas.metrics import AnswerRelevancy as relevancy_cls
        except ImportError as exc:
            raise EvaluationError(
                "Installed RAGAS version exposes no supported answer relevancy metric"
            ) from exc

    if evaluator_llm is None or evaluator_embeddings is None:
        raise EvaluationError("RAGAS evaluation requires evaluator LLM and embeddings wrappers")

    # pragma: no cover - requires live RAGAS + evaluator wrappers
    try:
        metric_instances = [
            Faithfulness(llm=evaluator_llm),
            relevancy_cls(llm=evaluator_llm, embeddings=evaluator_embeddings),
            LLMContextPrecisionWithReference(llm=evaluator_llm),
            LLMContextRecall(llm=evaluator_llm),
            FactualCorrectness(llm=evaluator_llm),
        ]
        result = evaluate(
            dataset=EvaluationDataset.from_list(rows),
            metrics=metric_instances,
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
        )
    except RAGForgeError:
        raise
    except Exception as exc:  # noqa: BLE001 - never expose judge payloads/credentials
        raise EvaluationError("RAGAS evaluation failed") from exc

    # pragma: no cover - requires live RAGAS result objects
    if hasattr(result, "to_pandas"):
        frame = result.to_pandas()
        per_sample = _frame_to_per_sample(frame)
        score_map: dict[str, Any] = {}
        for metric_name in _RAGAS_METRIC_NAMES:
            values = [row.get(metric_name) for row in per_sample]
            defined = [value for value in values if value is not None]
            if defined:
                score_map[metric_name] = round(sum(defined) / len(defined), 6)
        return {
            "metric_names": list(score_map.keys()),
            "scores": score_map,
            "per_sample": per_sample,
        }
    if isinstance(result, Mapping):  # pragma: no cover - depends on RAGAS version
        return {
            "metric_names": [_canonical_metric(str(key)) for key in result],
            "scores": dict(result),
            "per_sample": [],
        }
    raise EvaluationError("RAGAS evaluation returned an unsupported result")  # pragma: no cover


class RagasAdapter:
    """Thin adapter around optional RAGAS generation evaluation."""

    def __init__(
        self,
        *,
        evaluator_llm: Any = None,
        evaluator_embeddings: Any = None,
        runner: Runner | None = None,
    ) -> None:
        self.evaluator_llm = evaluator_llm
        self.evaluator_embeddings = evaluator_embeddings
        self._runner = runner

    @property
    def is_available(self) -> bool:
        if self._runner is not None:
            return True
        return (
            ragas_available()
            and self.evaluator_llm is not None
            and self.evaluator_embeddings is not None
        )

    def provenance(self) -> dict[str, Any]:
        """Record judge/configuration provenance for reproducible comparisons."""
        return {
            "adapter": "ragas",
            "transport": "injected_runner" if self._runner is not None else "ragas_evaluate",
            "ragas_version": _ragas_package_version(),
            "evaluator_llm": _evaluator_identity(self.evaluator_llm),
            "evaluator_embeddings": _evaluator_identity(self.evaluator_embeddings),
        }

    def evaluate(self, samples: Sequence[RagasSample]) -> RagasOutcome:
        if not samples:
            raise AppValidationError("RAGAS evaluation requires at least one sample")
        if not self.is_available:
            raise AppValidationError(
                "RAGAS evaluation is unavailable: install the optional 'ragas' extra and "
                "configure evaluator LLM and embeddings wrappers"
            )
        rows = [
            {
                "user_input": sample.user_input,
                "response": sample.response,
                "retrieved_contexts": list(sample.retrieved_contexts),
                "reference": sample.reference,
            }
            for sample in samples
        ]
        try:
            if self._runner is not None:
                raw = self._runner(rows, self.evaluator_llm, self.evaluator_embeddings)
            else:
                raw = _run_default_ragas(
                    rows,
                    evaluator_llm=self.evaluator_llm,
                    evaluator_embeddings=self.evaluator_embeddings,
                )
        except RAGForgeError:
            raise
        except Exception as exc:  # noqa: BLE001 - judge errors must stay generic
            raise EvaluationError("RAGAS evaluation failed") from exc
        metric_names, scores, per_sample = _normalize_result(
            raw, sample_ids=[sample.sample_id for sample in samples]
        )
        return RagasOutcome(
            metric_names=metric_names,
            scores=scores,
            per_sample=tuple(per_sample),
        )
