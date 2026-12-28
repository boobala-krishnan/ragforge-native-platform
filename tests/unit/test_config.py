from __future__ import annotations

import pytest
from pydantic import ValidationError

from ragforge.core.config import Settings


def test_defaults_are_offline_friendly() -> None:
    settings = Settings(_env_file=None)
    assert settings.embedding_provider == "fake"
    assert settings.embedding_model_name == "fake-hash-v1"
    assert settings.llm_provider == "fake"
    assert settings.llm_model_name == "fake-grounded-v1"
    assert settings.embedding_dimension == 1536
    assert settings.api_key is None


def test_blank_optional_values_become_none() -> None:
    settings = Settings(
        _env_file=None,
        embedding_model="",
        llm_model="   ",
        embedding_api_key="",
        retrieval_min_similarity="",
    )
    assert settings.embedding_model is None
    assert settings.llm_model is None
    assert settings.embedding_api_key is None
    assert settings.retrieval_min_similarity is None


def test_provider_model_defaults() -> None:
    settings = Settings(
        _env_file=None,
        embedding_provider="openai",
        llm_provider="openai",
    )
    assert settings.embedding_model_name == "text-embedding-3-small"
    assert settings.llm_model_name == "gpt-4o-mini"


def test_invalid_chunk_overlap_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size=100, chunk_overlap=100)


def test_top_k_cannot_exceed_max() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, retrieval_top_k=51, retrieval_max_top_k=50)


def test_production_requires_api_key() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, environment="production", api_key=None)
    settings = Settings(_env_file=None, environment="production", api_key="test-key")
    assert settings.api_key is not None


def test_secrets_are_masked_in_repr_and_dump() -> None:
    secret = "sk-super-secret-value-1234567890"
    settings = Settings(_env_file=None, embedding_api_key=secret, api_key="key-secret-xyz")
    assert secret not in repr(settings)
    assert secret not in str(settings)
    assert "key-secret-xyz" not in repr(settings)
    dumped = settings.model_dump()
    assert dumped["embedding_api_key"] is not None
    assert secret not in str(dumped)


def test_env_validation_error_names_field() -> None:
    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None, embedding_dimension=0)
    assert "embedding_dimension" in str(exc_info.value)
