"""Versioned evaluation dataset loading and validation.

Supported file formats inside the configured dataset directory:

- ``<name>.json``: an object with ``name``, ``version``, optional
  ``description``/``metadata`` and a non-empty ``samples`` list.
- ``<name>.jsonl``: one sample object per non-empty line. The dataset name is
  the file stem and the version is ``sha256:<first 16 hex chars of file>``.

Each sample has a unique ``id``, a ``question``, optional ``expected_answer``
(required for generation evaluation), optional ``metadata`` and at least one
relevance label mode:

- ``relevant_chunk_ids``: chunk-level labels (UUID strings);
- ``relevant_document_ids`` or ``relevant_document_filenames``: document-level
  labels (use one field, not both).

Mixing chunk-level and document-level labels in one sample is rejected because
the two granularities produce different rankings and metric denominators.
Mixing ``relevant_document_ids`` and ``relevant_document_filenames`` in one
sample is also rejected so filename labels are never silently ignored.
Filenames are trimmed of surrounding whitespace during validation.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ragforge.core.errors import AppValidationError, NotFoundError
from ragforge.retrieval.service import MAX_QUERY_CHARS

_DATASET_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$")
_MAX_DATASET_BYTES = 5 * 1024 * 1024
_MAX_EXPECTED_ANSWER_CHARS = 20_000
_MAX_METADATA_CHARS = 16_384


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


class _SampleModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=100)
    question: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    expected_answer: str = Field(default="", max_length=_MAX_EXPECTED_ANSWER_CHARS)
    relevant_chunk_ids: list[uuid.UUID] = Field(default_factory=list)
    relevant_document_ids: list[uuid.UUID] = Field(default_factory=list)
    relevant_document_filenames: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or _has_control_chars(cleaned):
            raise ValueError("sample id must be non-empty and contain no control characters")
        return cleaned

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be empty")
        return cleaned

    @field_validator("relevant_document_filenames")
    @classmethod
    def _validate_filenames(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for filename in value:
            normalized = filename.strip()
            if not normalized or len(normalized) > 255:
                raise ValueError("relevant_document_filenames entries must be 1-255 characters")
            if _has_control_chars(normalized):
                raise ValueError("relevant_document_filenames must not contain control characters")
            cleaned.append(normalized)
        return cleaned

    @field_validator("relevant_chunk_ids", "relevant_document_ids", "relevant_document_filenames")
    @classmethod
    def _reject_duplicate_labels(cls, value: list[Any]) -> list[Any]:
        if len(value) != len(set(value)):
            raise ValueError("relevance label lists must not contain duplicates")
        return value

    @field_validator("metadata")
    @classmethod
    def _validate_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            encoded = json.dumps(value, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("metadata must be JSON-serializable") from exc
        if len(encoded) > _MAX_METADATA_CHARS:
            raise ValueError("sample metadata is too large")
        return value

    @model_validator(mode="after")
    def _validate_labels(self) -> _SampleModel:
        has_chunk_labels = bool(self.relevant_chunk_ids)
        has_document_labels = bool(self.relevant_document_ids or self.relevant_document_filenames)
        if not has_chunk_labels and not has_document_labels:
            raise ValueError(
                "each sample needs at least one of relevant_chunk_ids, "
                "relevant_document_ids, or relevant_document_filenames"
            )
        if has_chunk_labels and has_document_labels:
            raise ValueError(
                "mixing chunk-level and document-level relevance labels is not supported"
            )
        if self.relevant_document_ids and self.relevant_document_filenames:
            raise ValueError(
                "mixing relevant_document_ids and relevant_document_filenames in one "
                "sample is not supported"
            )
        return self


class _DatasetFileModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=100)
    version: str = Field(min_length=1, max_length=64)
    description: str = Field(default="", max_length=2_000)
    metadata: dict[str, Any] = Field(default_factory=dict)
    samples: list[_SampleModel] = Field(min_length=1)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        if not _DATASET_NAME_RE.fullmatch(value):
            raise ValueError(
                "dataset name must start with a letter/digit and contain only "
                "letters, digits, '.', '_' or '-'"
            )
        return value

    @field_validator("version")
    @classmethod
    def _validate_version(cls, value: str) -> str:
        if _has_control_chars(value):
            raise ValueError("dataset version must not contain control characters")
        return value

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> _DatasetFileModel:
        ids = [sample.id for sample in self.samples]
        if len(ids) != len(set(ids)):
            raise ValueError("sample ids must be unique within a dataset")
        return self


@dataclass(frozen=True, slots=True)
class EvaluationSample:
    id: str
    question: str
    expected_answer: str = ""
    relevant_chunk_ids: tuple[uuid.UUID, ...] = ()
    relevant_document_ids: tuple[uuid.UUID, ...] = ()
    relevant_document_filenames: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def label_mode(self) -> Literal["chunk", "document"]:
        return "chunk" if self.relevant_chunk_ids else "document"

    def relevant_keys(self) -> tuple[str, ...]:
        """Stable identifiers used to match retrieved results for metrics."""
        if self.relevant_chunk_ids:
            return tuple(str(value) for value in self.relevant_chunk_ids)
        if self.relevant_document_ids:
            return tuple(str(value) for value in self.relevant_document_ids)
        return self.relevant_document_filenames

    def document_label_field(self) -> str | None:
        if self.relevant_chunk_ids:
            return None
        if self.relevant_document_ids:
            return "document_id"
        return "filename"


@dataclass(frozen=True, slots=True)
class EvaluationDataset:
    name: str
    version: str
    description: str
    samples: tuple[EvaluationSample, ...]
    metadata: dict[str, Any] = field(default_factory=dict)
    sha256: str = ""
    source_format: str = "json"

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "source_format": self.source_format,
            "sample_count": len(self.samples),
            "sha256": self.sha256,
        }


def _first_validation_error(exc: ValidationError) -> str:
    errors = exc.errors()
    if not errors:
        return "invalid dataset structure"
    first = errors[0]
    location = ".".join(str(part) for part in first.get("loc", ()))
    message = str(first.get("msg", "invalid value"))
    return f"{location}: {message}" if location else message


def _sample_from_model(model: _SampleModel) -> EvaluationSample:
    return EvaluationSample(
        id=model.id,
        question=model.question,
        expected_answer=model.expected_answer,
        relevant_chunk_ids=tuple(model.relevant_chunk_ids),
        relevant_document_ids=tuple(model.relevant_document_ids),
        relevant_document_filenames=tuple(model.relevant_document_filenames),
        metadata=dict(model.metadata),
    )


def _validate_sample_uniqueness(samples: list[EvaluationSample]) -> None:
    ids = [sample.id for sample in samples]
    if len(ids) != len(set(ids)):
        raise AppValidationError("Evaluation dataset is invalid: sample ids must be unique")


def _from_json(text: str, *, sha256: str) -> EvaluationDataset:
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise AppValidationError("Evaluation dataset is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise AppValidationError("Evaluation dataset JSON must be an object with a 'samples' list")
    try:
        model = _DatasetFileModel.model_validate(payload)
    except ValidationError as exc:
        raise AppValidationError(
            f"Evaluation dataset is invalid: {_first_validation_error(exc)}"
        ) from exc
    return EvaluationDataset(
        name=model.name,
        version=model.version,
        description=model.description,
        samples=tuple(_sample_from_model(sample) for sample in model.samples),
        metadata=dict(model.metadata),
        sha256=sha256,
        source_format="json",
    )


def _from_jsonl(text: str, *, stem: str, sha256: str) -> EvaluationDataset:
    samples: list[EvaluationSample] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except (json.JSONDecodeError, RecursionError) as exc:
            raise AppValidationError(
                f"Evaluation dataset JSONL line {line_number} is not valid JSON"
            ) from exc
        if not isinstance(payload, dict):
            raise AppValidationError(
                f"Evaluation dataset JSONL line {line_number} must be a JSON object"
            )
        try:
            sample_model = _SampleModel.model_validate(payload)
        except ValidationError as exc:
            raise AppValidationError(
                f"Evaluation dataset line {line_number} is invalid: {_first_validation_error(exc)}"
            ) from exc
        samples.append(_sample_from_model(sample_model))
    if not samples:
        raise AppValidationError("Evaluation dataset JSONL contains no samples")
    if not _DATASET_NAME_RE.fullmatch(stem):
        raise AppValidationError(
            "Evaluation dataset file name must start with a letter/digit and contain only "
            "letters, digits, '.', '_' or '-'"
        )
    _validate_sample_uniqueness(samples)
    return EvaluationDataset(
        name=stem,
        version=f"sha256:{sha256[:16]}",
        description="",
        samples=tuple(samples),
        metadata={},
        sha256=sha256,
        source_format="jsonl",
    )


def load_dataset_file(path: Path, *, max_queries: int) -> EvaluationDataset:
    """Load and validate a versioned retrieval/generation evaluation dataset."""
    suffix = path.suffix.lower()
    if suffix not in (".json", ".jsonl"):
        raise AppValidationError("Evaluation dataset file must be .json or .jsonl")
    if not path.is_file():
        raise NotFoundError("Evaluation dataset not found")
    size = path.stat().st_size
    if size > _MAX_DATASET_BYTES:
        raise AppValidationError("Evaluation dataset file exceeds the 5 MiB size limit")
    try:
        with path.open("rb") as handle:
            data = handle.read(_MAX_DATASET_BYTES + 1)
        if len(data) > _MAX_DATASET_BYTES:
            raise AppValidationError("Evaluation dataset file exceeds the 5 MiB size limit")
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AppValidationError("Evaluation dataset must be UTF-8 encoded") from exc
    sha256 = hashlib.sha256(data).hexdigest()
    if suffix == ".json":
        dataset = _from_json(text, sha256=sha256)
    else:
        dataset = _from_jsonl(text, stem=path.stem, sha256=sha256)
    if len(dataset.samples) > max_queries:
        raise AppValidationError(
            f"Evaluation dataset has {len(dataset.samples)} queries, exceeding the "
            f"configured maximum of {max_queries}"
        )
    return dataset


def load_dataset_by_name(name: str, *, directory: Path, max_queries: int) -> EvaluationDataset:
    """Resolve a dataset name inside the configured directory (no path traversal)."""
    if not _DATASET_NAME_RE.fullmatch(name):
        raise AppValidationError(
            "Dataset name must start with a letter/digit and contain only "
            "letters, digits, '.', '_' or '-'"
        )
    base = directory.resolve()
    for suffix in (".json", ".jsonl"):
        candidate = (base / f"{name}{suffix}").resolve()
        if not candidate.is_relative_to(base):
            raise AppValidationError("Dataset name resolves outside the dataset directory")
        if candidate.is_file():
            return load_dataset_file(candidate, max_queries=max_queries)
    raise NotFoundError("Evaluation dataset not found")
