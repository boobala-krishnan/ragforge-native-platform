"""LLM provider factory."""

from __future__ import annotations

from ragforge.core.config import Settings
from ragforge.generation.base import LLMProvider
from ragforge.generation.fake import FakeLLMProvider
from ragforge.generation.openai_provider import OpenAICompatibleLLMProvider


def build_llm_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "fake":
        return FakeLLMProvider(model=settings.llm_model_name)
    api_key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else None
    return OpenAICompatibleLLMProvider(
        model=settings.llm_model_name,
        base_url=settings.llm_base_url,
        api_key=api_key,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        default_temperature=settings.llm_temperature,
        default_max_tokens=settings.llm_max_tokens,
    )
