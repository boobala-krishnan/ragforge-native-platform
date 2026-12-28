from __future__ import annotations

import json
import uuid

import httpx
import pytest

from ragforge.core.errors import (
    ProviderConfigurationError,
    ProviderError,
    ProviderUnavailableError,
)
from ragforge.db.records import ChunkRecord, RetrievedChunk
from ragforge.generation.base import ChatMessage
from ragforge.generation.citations import validate_answer
from ragforge.generation.factory import build_llm_provider
from ragforge.generation.fake import FakeLLMProvider
from ragforge.generation.openai_provider import OpenAICompatibleLLMProvider
from ragforge.generation.prompts import build_grounded_prompt
from tests.conftest import make_settings


def _hit(content: str, index: int = 0) -> RetrievedChunk:
    chunk = ChunkRecord(
        id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        chunk_index=index,
        content=content,
        token_count=8,
        metadata={"page": index + 1},
    )
    return RetrievedChunk(
        chunk=chunk,
        score=0.9 - 0.1 * index,
        document_id=chunk.document_id,
        document_filename=f"doc{index}.txt",
    )


def test_fake_llm_provider_quotes_evidence_with_valid_citations() -> None:
    provider = FakeLLMProvider()
    hits = [
        _hit("Retrieval uses pgvector cosine similarity.", 0),
        _hit("Citations [n] map to sources.", 1),
    ]
    prompt = build_grounded_prompt("How does retrieval work?", hits)
    messages = list(prompt.messages)
    first = provider.generate(messages)

    assert first.provider == "fake" and first.model == "fake-grounded-v1"
    assert first.text.startswith("Based on the provided evidence,")
    assert "[1]" in first.text and "[2]" in first.text
    assert first.prompt_tokens > 0 and first.completion_tokens > 0
    assert first.latency_ms >= 0
    validated = validate_answer(first.text, hits)
    assert validated.abstained is False
    assert [citation.source_number for citation in validated.citations] == [1, 2]

    second = provider.generate(messages)
    assert second.text == first.text
    assert len(provider.calls) == 2


def test_fake_llm_provider_abstains_when_no_evidence_block() -> None:
    provider = FakeLLMProvider()
    result = provider.generate([ChatMessage(role="user", content="No markers here.")])
    assert "[1]" not in result.text
    assert "don't have enough information" in result.text


def test_factory_builds_fake_and_guards_keyless_openai() -> None:
    provider = build_llm_provider(make_settings())
    assert isinstance(provider, FakeLLMProvider)
    assert provider.model == "fake-grounded-v1"
    configured = build_llm_provider(make_settings(llm_provider="fake", llm_model="custom-llm"))
    assert configured.model == "custom-llm"

    with pytest.raises(ProviderConfigurationError):
        build_llm_provider(
            make_settings(
                llm_provider="openai",
                llm_base_url="https://api.openai.com/v1",
            )
        )


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _success_body(text: str = "Grounded answer [1].") -> dict:
    return {
        "id": "chatcmpl-test",
        "model": "served-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 42, "completion_tokens": 9, "total_tokens": 51},
    }


def test_openai_provider_sends_system_and_user_messages_and_parses_usage() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json=_success_body())

    provider = OpenAICompatibleLLMProvider(
        model="requested-model",
        base_url="https://llm.example.test/v1/",
        api_key="secret-key-123",
        default_temperature=0.2,
        default_max_tokens=256,
        client=_client(handler),
    )
    messages = [
        ChatMessage(role="system", content="System rules"),
        ChatMessage(role="user", content="Evidence and question"),
    ]
    result = provider.generate(messages)

    assert len(captured) == 1
    request = captured[0]
    assert str(request.url) == "https://llm.example.test/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer secret-key-123"
    assert request.headers["content-type"] == "application/json"
    payload = json.loads(request.content)
    assert payload == {
        "model": "requested-model",
        "messages": [
            {"role": "system", "content": "System rules"},
            {"role": "user", "content": "Evidence and question"},
        ],
        "temperature": 0.2,
        "max_tokens": 256,
    }
    assert result.text == "Grounded answer [1]."
    assert result.provider == "openai"
    assert result.model == "served-model"
    assert result.prompt_tokens == 42 and result.completion_tokens == 9
    assert result.latency_ms >= 0

    override = provider.generate(messages, temperature=0.7, max_tokens=100)
    assert override.text == "Grounded answer [1]."
    override_payload = json.loads(captured[1].content)
    assert override_payload["temperature"] == 0.7
    assert override_payload["max_tokens"] == 100


def test_openai_provider_retries_429_5xx_and_timeouts_then_succeeds() -> None:
    outcomes: list[object] = [
        httpx.Response(429, headers={"Retry-After": "0.01"}),
        httpx.Response(503),
        httpx.ReadTimeout("timeout"),
        httpx.Response(200, json=_success_body("Recovered [1].")),
    ]
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    provider = OpenAICompatibleLLMProvider(
        model="m",
        base_url="https://example.test/v1",
        api_key="k",
        max_retries=3,
        client=_client(handler),
        sleep=sleeps.append,
    )
    result = provider.generate([ChatMessage(role="user", content="hello")])
    assert result.text == "Recovered [1]."
    assert len(outcomes) == 0
    assert len(sleeps) == 3
    assert sleeps[0] == pytest.approx(0.01)
    assert sleeps[1] >= 0 and sleeps[2] >= 0


def test_openai_provider_does_not_retry_4xx_and_never_leaks_secrets() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(
            400,
            json={"error": {"message": "bad request for key sk-leakme12345 at C:\\secret\\path"}},
        )

    provider = OpenAICompatibleLLMProvider(
        model="m",
        base_url="https://example.test/v1",
        api_key="sk-super-secret-value",
        max_retries=3,
        client=_client(handler),
    )
    with pytest.raises(ProviderError) as exc_info:
        provider.generate([ChatMessage(role="user", content="hello")])
    assert len(calls) == 1
    message = str(exc_info.value)
    assert "sk-super-secret-value" not in message
    assert "sk-leakme12345" not in message
    assert "C:\\secret" not in message
    assert "status 400" in message


def test_openai_provider_exhausted_retries_raise_unavailable() -> None:
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        raise httpx.ConnectTimeout("timeout")

    provider = OpenAICompatibleLLMProvider(
        model="m",
        base_url="https://example.test/v1",
        api_key="k",
        max_retries=2,
        client=_client(handler),
        sleep=lambda _: None,
    )
    with pytest.raises(ProviderUnavailableError):
        provider.generate([ChatMessage(role="user", content="hello")])
    assert len(attempts) == 3


def test_openai_provider_rejects_malformed_or_empty_responses() -> None:
    bodies = [
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"choices": [{"message": {"content": "   "}}]}),
        httpx.Response(200, json={"unexpected": True}),
        httpx.Response(200, text="not json"),
    ]
    for response in bodies:
        provider = OpenAICompatibleLLMProvider(
            model="m",
            base_url="https://example.test/v1",
            api_key="k",
            client=_client(lambda request, response=response: response),
        )
        with pytest.raises(ProviderError):
            provider.generate([ChatMessage(role="user", content="hello")])

    provider = OpenAICompatibleLLMProvider(
        model="m",
        base_url="https://example.test/v1",
        api_key="k",
        client=_client(lambda request: httpx.Response(200, json=_success_body())),
    )
    with pytest.raises(ProviderError):
        provider.generate([])
