"""Deterministic offline LLM provider for tests and local development.

It extracts evidence blocks from the grounded prompt and cites them. It has no
language understanding and must not be used to claim generation quality.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence

from ragforge.generation.base import ChatMessage, ChatResult, LLMProvider
from ragforge.ingestion.chunking import count_tokens

_ABSTENTION_TEXT = (
    "I don't have enough information in the provided sources to answer that question."
)
_BOUNDARY_RE = re.compile(
    r"<<<RAGFORGE_EVIDENCE:([0-9a-f]+)>>>\n?(.*?)\n?<<<END_RAGFORGE_EVIDENCE:\1>>>",
    re.DOTALL,
)
_SOURCE_HEADER_RE = re.compile(r"^\[(\d+)\] Source:.*$", re.MULTILINE)
_MAX_SNIPPET_WORDS = 30


def _extract_evidence(user_content: str) -> list[tuple[int, int, str]]:
    """Return (source_number, order, content) tuples from the prompt."""
    match = _BOUNDARY_RE.search(user_content)
    if match is None:
        return []
    block = match.group(2)
    headers = list(_SOURCE_HEADER_RE.finditer(block))
    entries: list[tuple[int, int, str]] = []
    for index, header in enumerate(headers):
        number = int(header.group(1))
        start = header.end()
        end = headers[index + 1].start() if index + 1 < len(headers) else len(block)
        content = " ".join(block[start:end].split())
        if content:
            entries.append((number, index, content))
    return entries


def _snippet(text: str) -> str:
    words = text.split()
    snippet = " ".join(words[:_MAX_SNIPPET_WORDS])
    if len(words) > _MAX_SNIPPET_WORDS:
        snippet += "..."
    return snippet


class FakeLLMProvider(LLMProvider):
    name = "fake"

    def __init__(self, *, model: str = "fake-grounded-v1") -> None:
        self.model = model
        self.calls: list[list[ChatMessage]] = []

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResult:
        started = time.perf_counter()
        message_list = list(messages)
        self.calls.append(message_list)
        user_content = "\n".join(
            message.content for message in message_list if message.role == "user"
        )
        evidence = _extract_evidence(user_content)
        if not evidence:
            text = _ABSTENTION_TEXT
        else:
            first_number, _, first_content = evidence[0]
            pieces = [
                f"Based on the provided evidence, {_snippet(first_content)} [{first_number}]."
            ]
            if len(evidence) > 1:
                second_number, _, second_content = evidence[1]
                pieces.append(f"Additionally, {_snippet(second_content)} [{second_number}].")
            text = " ".join(pieces)
        prompt_tokens = count_tokens("\n".join(m.content for m in message_list))
        completion_tokens = count_tokens(text)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return ChatResult(
            text=text,
            provider=self.name,
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
        )
