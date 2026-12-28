from __future__ import annotations

import dataclasses
import importlib.util
import uuid
from pathlib import Path
from types import ModuleType

import pytest

from ragforge.db.memory_repository import InMemoryRepository
from ragforge.db.provider import MemoryRepositoryProvider
from ragforge.db.records import DocumentRecord
from ragforge.embeddings.fake import FakeEmbeddingProvider
from tests.conftest import make_settings

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "run_baseline.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ragforge_run_baseline", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


baseline = _load_script()


def _settings(tmp_path: Path, **overrides):
    defaults = {
        "storage_dir": tmp_path / "uploads",
        "chunk_size": 400,
        "chunk_overlap": 60,
        "embedding_dimension": 32,
    }
    defaults.update(overrides)
    return make_settings(**defaults)


def _provider() -> FakeEmbeddingProvider:
    return FakeEmbeddingProvider(dimension=32, model="fake-hash-v1")


def _write_samples(tmp_path: Path, name: str = "alpha.txt") -> Path:
    samples_dir = tmp_path / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    (samples_dir / name).write_text(
        "RAGForge stores vectors in PostgreSQL with pgvector. " * 20,
        encoding="utf-8",
    )
    return samples_dir


def test_baseline_name_rejects_path_traversal_and_accepts_safe_stems() -> None:
    args = baseline._parse_args(["--name", "baseline_v2.0-final"])
    assert args.name == "baseline_v2.0-final"
    for bad in ("../escape", "dir/name", "dir\\name", " bad", ""):
        with pytest.raises(SystemExit):
            baseline._parse_args(["--name", bad])


def test_baseline_retrieval_flags_default_and_validate_choices() -> None:
    defaults = baseline._parse_args([])
    assert defaults.strategy == "vector"
    assert defaults.reranker == "none"

    hybrid = baseline._parse_args(["--strategy", "hybrid", "--reranker", "lexical"])
    assert hybrid.strategy == "hybrid"
    assert hybrid.reranker == "lexical"

    with pytest.raises(SystemExit):
        baseline._parse_args(["--strategy", "semantic"])
    with pytest.raises(SystemExit):
        baseline._parse_args(["--reranker", "cross-encoder"])


def test_document_matches_baseline_detects_any_stale_configuration(tmp_path) -> None:
    settings = _settings(tmp_path)
    provider = _provider()
    repository = InMemoryRepository()
    provider_scope = MemoryRepositoryProvider(repository)
    samples_dir = _write_samples(tmp_path)

    ids = baseline._ensure_sample_corpus(settings, provider_scope, provider, samples_dir)
    document = repository.get_document(uuid.UUID(ids[0]))
    assert document is not None
    assert baseline._document_matches_baseline(document, settings, provider) is True

    mismatches = [
        dataclasses.replace(document, status="failed"),
        dataclasses.replace(document, parser_version="text:0.0"),
        dataclasses.replace(document, chunk_strategy="other"),
        dataclasses.replace(document, chunk_size=settings.chunk_size + 1),
        dataclasses.replace(document, chunk_overlap=settings.chunk_overlap + 1),
        dataclasses.replace(document, metadata={"tokenizer": "other-tokenizer"}),
        dataclasses.replace(document, embedding_provider="other"),
        dataclasses.replace(document, embedding_model="other-model"),
        dataclasses.replace(document, embedding_dimension=settings.embedding_dimension + 1),
    ]
    for stale in mismatches:
        assert baseline._document_matches_baseline(stale, settings, provider) is False
    assert (
        baseline._document_matches_baseline(
            document, settings, FakeEmbeddingProvider(dimension=32, model="other-model")
        )
        is False
    )
    assert (
        baseline._document_matches_baseline(
            document, settings, FakeEmbeddingProvider(dimension=64, model="fake-hash-v1")
        )
        is False
    )


def test_ensure_sample_corpus_reingests_when_chunking_changes(tmp_path) -> None:
    settings = _settings(tmp_path)
    provider = _provider()
    repository = InMemoryRepository()
    provider_scope = MemoryRepositoryProvider(repository)
    samples_dir = _write_samples(tmp_path)

    first_ids = baseline._ensure_sample_corpus(settings, provider_scope, provider, samples_dir)
    first_document = repository.get_document(uuid.UUID(first_ids[0]))
    assert first_document is not None
    assert first_document.chunk_size == 400

    changed = _settings(tmp_path, chunk_size=200, chunk_overlap=20)
    second_ids = baseline._ensure_sample_corpus(changed, provider_scope, provider, samples_dir)

    assert second_ids == first_ids
    stored = repository.get_document(uuid.UUID(second_ids[0]))
    assert stored is not None
    assert stored.status == "indexed"
    assert stored.chunk_size == 200
    assert stored.chunk_overlap == 20
    assert baseline._document_matches_baseline(stored, changed, provider) is True
    assert len(repository.list_chunks(stored.id)) >= 1


def test_ensure_sample_corpus_rejects_stale_same_filename_with_different_content(
    tmp_path,
) -> None:
    settings = _settings(tmp_path)
    provider = _provider()
    repository = InMemoryRepository()
    repository.add_document(
        DocumentRecord(
            id=uuid.uuid4(),
            filename="alpha.txt",
            content_type="text/plain",
            size_bytes=10,
            checksum_sha256="f" * 64,
            storage_key="stale.txt",
            status="indexed",
        )
    )
    provider_scope = MemoryRepositoryProvider(repository)
    samples_dir = _write_samples(tmp_path)

    with pytest.raises(SystemExit, match="already registered with different content"):
        baseline._ensure_sample_corpus(settings, provider_scope, provider, samples_dir)


def test_ensure_sample_corpus_rejects_same_content_under_different_filename(tmp_path) -> None:
    settings = _settings(tmp_path)
    provider = _provider()
    repository = InMemoryRepository()
    provider_scope = MemoryRepositoryProvider(repository)
    samples_dir = _write_samples(tmp_path)

    ids = baseline._ensure_sample_corpus(settings, provider_scope, provider, samples_dir)
    document_id = uuid.UUID(ids[0])
    updated = repository.update_document(document_id, filename="renamed.txt")
    assert updated is not None

    with pytest.raises(SystemExit, match="already registered"):
        baseline._ensure_sample_corpus(settings, provider_scope, provider, samples_dir)
