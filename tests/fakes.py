from __future__ import annotations

from collections.abc import Sequence

from ragforge.generation.base import ChatMessage, ChatResult, LLMProvider


class StaticLLMProvider(LLMProvider):
    """Test double returning a fixed answer or raising a fixed error."""

    name = "stub"

    def __init__(
        self,
        text: str = "Stub answer [1].",
        *,
        model: str = "stub-model",
        error: Exception | None = None,
    ) -> None:
        self.text = text
        self.model = model
        self.error = error
        self.calls: list[dict[str, object]] = []

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResult:
        self.calls.append(
            {
                "messages": list(messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if self.error is not None:
            raise self.error
        return ChatResult(
            text=self.text,
            provider=self.name,
            model=self.model,
            prompt_tokens=11,
            completion_tokens=7,
            latency_ms=1.5,
        )
