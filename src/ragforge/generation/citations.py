"""Citation validation and fail-closed answer abstention."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ragforge.db.records import RetrievedChunk
from ragforge.retrieval.service import score_type_for

ABSTENTION_MESSAGE = (
    "I don't have enough information in the provided sources to answer that question."
)

# Bound digits so untrusted model output cannot trigger Python's integer
# string-conversion limit (ValueError) or huge integer allocation.
_CITATION_RE = re.compile(r"\[(\d{1,9})\]")
_OVERLONG_CITATION_RE = re.compile(r"\[\d{10,}\]")


@dataclass(frozen=True, slots=True)
class Citation:
    source_number: int
    chunk_id: Any
    document_id: Any
    filename: str
    chunk_index: int
    page: int | None
    section: str | None
    score: float
    score_type: str
    rerank_score: float | None
    retrieval_source: str


@dataclass(frozen=True, slots=True)
class ValidatedAnswer:
    answer: str
    abstained: bool
    abstention_reason: str | None
    citations: tuple[Citation, ...]
    invalid_citations: tuple[int, ...]


def _page(metadata: dict[str, Any]) -> int | None:
    page = metadata.get("page")
    return page if isinstance(page, int) and not isinstance(page, bool) else None


def _section(metadata: dict[str, Any]) -> str | None:
    section = metadata.get("section")
    return section if isinstance(section, str) and section else None


def _tidied(text: str) -> str:
    text = re.sub(r"[ \t]+([.,;:!?])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return text.strip()


def validate_answer(raw_text: str, sources: Sequence[RetrievedChunk]) -> ValidatedAnswer:
    """Validate ``[n]`` markers against retrieved sources 1..N.

    Unknown markers are stripped and reported. If sources exist but no valid
    citation remains (or the answer is empty), the result fails closed to a
    standard abstention with no citations.
    """
    valid_numbers = set(range(1, len(sources) + 1))
    cited_in_order: list[int] = []

    def _replace(match: re.Match[str]) -> str:
        number = int(match.group(1))
        if number in valid_numbers:
            if number not in cited_in_order:
                cited_in_order.append(number)
            return f"[{number}]"
        return ""

    # Overlong markers can never reference a real source; strip them without
    # converting to int (they are not representable in invalid_citations).
    text = _OVERLONG_CITATION_RE.sub("", raw_text or "")
    stripped = _CITATION_RE.sub(_replace, text)
    answer = _tidied(stripped)
    invalid = sorted(
        {
            int(match.group(1))
            for match in _CITATION_RE.finditer(text)
            if int(match.group(1)) not in valid_numbers
        }
    )
    if not sources or not valid_numbers:
        return ValidatedAnswer(
            answer=ABSTENTION_MESSAGE,
            abstained=True,
            abstention_reason="no_relevant_sources",
            citations=(),
            invalid_citations=tuple(invalid),
        )
    if not cited_in_order:
        return ValidatedAnswer(
            answer=ABSTENTION_MESSAGE,
            abstained=True,
            abstention_reason="no_valid_citations",
            citations=(),
            invalid_citations=tuple(invalid),
        )
    content_without_markers = _tidied(_CITATION_RE.sub("", answer))
    if not any(ch.isalnum() for ch in content_without_markers):
        return ValidatedAnswer(
            answer=ABSTENTION_MESSAGE,
            abstained=True,
            abstention_reason="empty_answer",
            citations=(),
            invalid_citations=tuple(invalid),
        )
    citations: list[Citation] = []
    for number in cited_in_order:
        hit = sources[number - 1]
        metadata = dict(hit.chunk.metadata or {})
        citations.append(
            Citation(
                source_number=number,
                chunk_id=hit.chunk.id,
                document_id=hit.document_id,
                filename=hit.document_filename,
                chunk_index=hit.chunk.chunk_index,
                page=_page(metadata),
                section=_section(metadata),
                score=hit.score,
                score_type=score_type_for(hit.retrieval_source),
                rerank_score=hit.rerank_score,
                retrieval_source=hit.retrieval_source,
            )
        )
    return ValidatedAnswer(
        answer=answer,
        abstained=False,
        abstention_reason=None,
        citations=tuple(citations),
        invalid_citations=tuple(invalid),
    )
