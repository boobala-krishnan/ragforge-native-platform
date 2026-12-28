"""OpenAI-compatible chat completions provider using httpx."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

import httpx

from ragforge.core.errors import (
    ProviderConfigurationError,
    ProviderError,
    ProviderUnavailableError,
)
from ragforge.core.retry import RetryableCallError, call_with_retries
from ragforge.generation.base import ChatMessage, ChatResult, LLMProvider


class OpenAICompatibleLLMProvider(LLMProvider):
    name = "openai"

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str | None,
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
        default_temperature: float = 0.0,
        default_max_tokens: int = 700,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key and "api.openai.com" in base_url:
            raise ProviderConfigurationError(
                "RAGFORGE_LLM_API_KEY is required for the OpenAI chat endpoint"
            )
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens
        self._client = client
        self._sleep = sleep

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResult:
        if not messages:
            raise ProviderError("At least one chat message is required")
        started = time.perf_counter()
        payload = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": (self.default_temperature if temperature is None else temperature),
            "max_tokens": self.default_max_tokens if max_tokens is None else max_tokens,
        }

        def _request() -> dict[str, Any]:
            try:
                response = client.post(
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(),
                    json=payload,
                    timeout=self.timeout_seconds,
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                raise RetryableCallError("chat transport error") from exc
            if response.status_code == 429 or response.status_code >= 500:
                retry_after = response.headers.get("retry-after")
                try:
                    parsed = float(retry_after) if retry_after else None
                except ValueError:
                    parsed = None
                raise RetryableCallError("chat transient error", retry_after=parsed)
            if response.status_code >= 400:
                # Never echo upstream bodies: they may contain request data.
                raise ProviderError(
                    f"Chat provider rejected the request (status {response.status_code})"
                )
            try:
                body = response.json()
                if not isinstance(body, dict):
                    raise ValueError("malformed response")
                return body
            except ValueError as exc:
                raise ProviderError("Chat provider returned a malformed response") from exc

        owns_client = self._client is None
        client = self._client or httpx.Client()
        try:
            try:
                body = call_with_retries(
                    _request,
                    max_retries=self.max_retries,
                    sleep=self._sleep,
                )
            except RetryableCallError as exc:
                raise ProviderUnavailableError(
                    "Chat provider is unavailable after retries"
                ) from exc
        finally:
            if owns_client:
                client.close()

        try:
            choices = body["choices"]
            if not isinstance(choices, list) or not choices:
                raise ValueError("empty choices")
            message = choices[0]["message"]
            text = message["content"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError("empty content")
            usage = body.get("usage") or {}
            prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
            completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
            response_model = body.get("model") if isinstance(body, dict) else None
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise ProviderError("Chat provider returned a malformed response") from exc

        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return ChatResult(
            text=text.strip(),
            provider=self.name,
            model=response_model
            if isinstance(response_model, str) and response_model
            else self.model,
            prompt_tokens=prompt_tokens if isinstance(prompt_tokens, int) else None,
            completion_tokens=(completion_tokens if isinstance(completion_tokens, int) else None),
            latency_ms=latency_ms,
        )
