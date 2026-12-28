"""LLM provider interface and chat message/result types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

ChatRole = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: ChatRole
    content: str


@dataclass(frozen=True, slots=True)
class ChatResult:
    text: str
    provider: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float = 0.0


class LLMProvider(ABC):
    """Provider abstraction for grounded answer generation."""

    name: str
    model: str

    @abstractmethod
    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResult:
        """Generate a completion for ``messages``.

        Implementations must send system instructions separately from user
        content, handle transient failures with bounded retries, never echo
        credentials, and raise ``ProviderError`` subclasses on failure.
        """
