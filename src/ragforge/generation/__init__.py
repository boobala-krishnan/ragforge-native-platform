"""Grounded generation: LLM providers, prompts, citations, and chat service."""

from ragforge.generation.base import ChatMessage, ChatResult, LLMProvider
from ragforge.generation.citations import (
    ABSTENTION_MESSAGE,
    Citation,
    ValidatedAnswer,
    validate_answer,
)
from ragforge.generation.factory import build_llm_provider
from ragforge.generation.fake import FakeLLMProvider
from ragforge.generation.openai_provider import OpenAICompatibleLLMProvider
from ragforge.generation.prompts import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    GroundedPrompt,
    build_grounded_prompt,
)
from ragforge.generation.service import ChatOutcome, ChatService, GenerationInfo

__all__ = [
    "ABSTENTION_MESSAGE",
    "PROMPT_VERSION",
    "SYSTEM_PROMPT",
    "ChatMessage",
    "ChatOutcome",
    "ChatResult",
    "ChatService",
    "Citation",
    "FakeLLMProvider",
    "GenerationInfo",
    "GroundedPrompt",
    "LLMProvider",
    "OpenAICompatibleLLMProvider",
    "ValidatedAnswer",
    "build_grounded_prompt",
    "build_llm_provider",
    "validate_answer",
]
