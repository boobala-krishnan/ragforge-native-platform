"""Grounded chat service: retrieve, prompt, generate, and validate citations."""

from __future__ import annotations

import time
from dataclasses import dataclass

from ragforge.core.config import Settings
from ragforge.db.records import RetrievedChunk
from ragforge.db.repository import Repository, RetrievalFilters
from ragforge.generation.base import ChatResult, LLMProvider
from ragforge.generation.citations import (
    ABSTENTION_MESSAGE,
    Citation,
    ValidatedAnswer,
    validate_answer,
)
from ragforge.generation.prompts import build_grounded_prompt
from ragforge.retrieval.service import (
    UNSET,
    RetrievalOutcome,
    RetrievalService,
    _Unset,
)


@dataclass(frozen=True, slots=True)
class GenerationInfo:
    provider: str
    model: str
    called: bool
    latency_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class ChatOutcome:
    query: str
    answer: str
    abstained: bool
    abstention_reason: str | None
    citations: tuple[Citation, ...]
    invalid_citations: tuple[int, ...]
    sources: tuple[RetrievedChunk, ...]
    retrieval: RetrievalOutcome
    generation: GenerationInfo
    total_latency_ms: float


class ChatService:
    """Full grounded RAG workflow over a repository scope."""

    def __init__(
        self,
        *,
        settings: Settings,
        retrieval_service: RetrievalService,
        llm_provider: LLMProvider,
    ) -> None:
        self.settings = settings
        self.retrieval_service = retrieval_service
        self.llm_provider = llm_provider

    def answer(
        self,
        repo: Repository,
        query: str,
        *,
        top_k: int | None = None,
        filters: RetrievalFilters | None = None,
        strategy: str | None = None,
        min_similarity: float | None | _Unset = UNSET,
        hybrid_candidate_k: int | None = None,
        rrf_k: int | None = None,
        reranker: str | None = None,
    ) -> ChatOutcome:
        started = time.perf_counter()
        retrieval = self.retrieval_service.search(
            repo,
            query,
            top_k=top_k,
            filters=filters,
            strategy=strategy,
            min_similarity=min_similarity,
            hybrid_candidate_k=hybrid_candidate_k,
            rrf_k=rrf_k,
            reranker=reranker,
        )
        return self._generate_from_retrieval(retrieval, started_at=started)

    def answer_from_retrieval(self, retrieval: RetrievalOutcome) -> ChatOutcome:
        """Generate and validate an answer for an already-computed retrieval.

        Used by evaluation so a query is embedded only once per run.
        """
        return self._generate_from_retrieval(retrieval, started_at=time.perf_counter())

    def _generate_from_retrieval(
        self, retrieval: RetrievalOutcome, *, started_at: float
    ) -> ChatOutcome:
        if not retrieval.results:
            return ChatOutcome(
                query=retrieval.query,
                answer=ABSTENTION_MESSAGE,
                abstained=True,
                abstention_reason="no_relevant_sources",
                citations=(),
                invalid_citations=(),
                sources=(),
                retrieval=retrieval,
                generation=GenerationInfo(
                    provider=self.llm_provider.name,
                    model=self.llm_provider.model,
                    called=False,
                ),
                total_latency_ms=round((time.perf_counter() - started_at) * 1000, 2),
            )

        prompt = build_grounded_prompt(retrieval.query, retrieval.results)
        result: ChatResult = self.llm_provider.generate(
            prompt.messages,
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
        )
        validated: ValidatedAnswer = validate_answer(result.text, retrieval.results)
        return ChatOutcome(
            query=retrieval.query,
            answer=validated.answer,
            abstained=validated.abstained,
            abstention_reason=validated.abstention_reason,
            citations=validated.citations,
            invalid_citations=validated.invalid_citations,
            sources=tuple(retrieval.results),
            retrieval=retrieval,
            generation=GenerationInfo(
                provider=result.provider,
                model=result.model,
                called=True,
                latency_ms=result.latency_ms,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
            ),
            total_latency_ms=round((time.perf_counter() - started_at) * 1000, 2),
        )
