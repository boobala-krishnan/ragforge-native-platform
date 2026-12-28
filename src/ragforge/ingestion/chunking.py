"""Configurable recursive chunker with approximate token accounting."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from ragforge.core.errors import AppValidationError
from ragforge.ingestion.normalize import normalize_blocks, normalize_text
from ragforge.ingestion.types import ChunkDraft, ParsedBlock, ParsedDocument

TOKENIZER_NAME = "approx-word-punct-v1"
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_SEPARATORS = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", "")


def count_tokens(text: str) -> int:
    """Deterministic approximate token count (words + punctuation).

    Normal words count as one token; unusually long runs count roughly one
    token per four characters so unbroken strings can still be split.
    """
    total = 0
    for match in _TOKEN_RE.finditer(text):
        token = match.group(0)
        total += math.ceil(len(token) / 4) if len(token) > 12 else 1
    return total


@dataclass(frozen=True, slots=True)
class ChunkConfig:
    strategy: str = "recursive"
    chunk_size: int = 400
    chunk_overlap: int = 60

    def __post_init__(self) -> None:
        if self.strategy != "recursive":
            raise AppValidationError(f"Unsupported chunk strategy: {self.strategy}")
        if self.chunk_size < 1:
            raise AppValidationError("chunk_size must be positive")
        if self.chunk_overlap < 0:
            raise AppValidationError("chunk_overlap must not be negative")
        if self.chunk_overlap >= self.chunk_size:
            raise AppValidationError("chunk_overlap must be smaller than chunk_size")


def _split_keep(text: str, separator: str) -> list[str]:
    if separator == "":
        return [text]
    parts = text.split(separator)
    if len(parts) == 1:
        return [text]
    pieces = [part + separator for part in parts[:-1]]
    if parts[-1]:
        pieces.append(parts[-1])
    return [piece for piece in pieces if piece]


def _hard_split(text: str, max_tokens: int) -> list[str]:
    pieces: list[str] = []
    remaining = text
    while remaining:
        if count_tokens(remaining) <= max_tokens:
            pieces.append(remaining)
            break
        low, high = 1, len(remaining)
        best = 1
        while low <= high:
            mid = (low + high) // 2
            if count_tokens(remaining[:mid]) <= max_tokens:
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        pieces.append(remaining[:best])
        remaining = remaining[best:]
    return pieces


def _split_text(text: str, max_tokens: int, separators: tuple[str, ...]) -> list[str]:
    if count_tokens(text) <= max_tokens:
        return [text] if text else []
    if not separators:
        return _hard_split(text, max_tokens)
    separator = separators[0]
    rest = separators[1:]
    if separator == "":
        return _hard_split(text, max_tokens)
    pieces = _split_keep(text, separator)
    if len(pieces) == 1:
        return _split_text(text, max_tokens, rest)
    result: list[str] = []
    for piece in pieces:
        if not piece.strip():
            continue
        if count_tokens(piece) <= max_tokens:
            result.append(piece)
        else:
            result.extend(_split_text(piece, max_tokens, rest))
    return result


def _pack_pieces(pieces: list[str], config: ChunkConfig) -> list[tuple[str, int]]:
    chunks: list[tuple[str, int]] = []
    current: list[str] = []
    current_tokens = 0

    def _overlap_tail() -> tuple[list[str], int]:
        if config.chunk_overlap <= 0:
            return [], 0
        tail: list[str] = []
        tail_tokens = 0
        for previous in reversed(current):
            piece_tokens = count_tokens(previous)
            if tail_tokens + piece_tokens <= config.chunk_overlap:
                tail.insert(0, previous)
                tail_tokens += piece_tokens
            else:
                break
        return tail, tail_tokens

    for piece in pieces:
        piece_tokens = count_tokens(piece)
        if piece_tokens > config.chunk_size:
            # Defensive: splitting should already guarantee this bound.
            piece = piece[: config.chunk_size]
            piece_tokens = count_tokens(piece)
        if current and current_tokens + piece_tokens > config.chunk_size:
            content = "".join(current).strip()
            if content:
                chunks.append((content, count_tokens(content)))
            tail, tail_tokens = _overlap_tail()
            if tail_tokens + piece_tokens > config.chunk_size:
                tail, tail_tokens = [], 0
            current = tail
            current_tokens = tail_tokens
        current.append(piece)
        current_tokens += piece_tokens
    content = "".join(current).strip()
    if content:
        chunks.append((content, count_tokens(content)))
    return chunks


class RecursiveChunker:
    def __init__(self, config: ChunkConfig) -> None:
        self.config = config

    def _chunk_group(
        self, blocks: list[ParsedBlock], *, source: str, start_index: int
    ) -> list[ChunkDraft]:
        first = blocks[0]
        join_sep = "\n" if first.kind in ("table_row", "table_header") else "\n\n"
        text = normalize_text(join_sep.join(block.text for block in blocks))
        pieces = _split_text(text, self.config.chunk_size, _SEPARATORS)
        heading_path = list(first.heading_path)
        base_metadata = {
            "source": source,
            "page": first.page,
            "heading_path": heading_path,
            "heading": heading_path[-1] if heading_path else None,
            "section": " > ".join(heading_path) if heading_path else None,
            "kind": first.kind,
            "chunk_strategy": self.config.strategy,
            "tokenizer": TOKENIZER_NAME,
        }
        base_metadata.update(first.metadata)
        drafts: list[ChunkDraft] = []
        for content, tokens in _pack_pieces(pieces, self.config):
            metadata = dict(base_metadata)
            metadata["char_count"] = len(content)
            drafts.append(
                ChunkDraft(
                    index=start_index + len(drafts),
                    content=content,
                    token_count=tokens,
                    metadata=metadata,
                )
            )
        return drafts

    def chunk_document(self, document: ParsedDocument, *, source: str) -> list[ChunkDraft]:
        blocks = normalize_blocks(document.blocks)
        # Coalesce consecutive blocks sharing page/heading/kind before splitting.
        groups: list[list[ParsedBlock]] = []
        for block in blocks:
            if groups:
                prev = groups[-1][0]
                if (
                    prev.page == block.page
                    and prev.heading_path == block.heading_path
                    and prev.kind == block.kind
                    and prev.metadata == block.metadata
                ):
                    groups[-1].append(block)
                    continue
            groups.append([block])
        drafts: list[ChunkDraft] = []
        for group in groups:
            drafts.extend(self._chunk_group(group, source=source, start_index=len(drafts)))
        return drafts

    def preview(self, text: str, *, source: str = "preview") -> list[ChunkDraft]:
        normalized = normalize_text(text)
        if not normalized:
            return []
        document = ParsedDocument(
            blocks=(ParsedBlock(text=normalized, kind="text"),),
            parser_name="preview",
            parser_version="1",
        )
        return self.chunk_document(document, source=source)


def build_chunk_config(
    *,
    strategy: str = "recursive",
    chunk_size: int,
    chunk_overlap: int,
) -> ChunkConfig:
    return ChunkConfig(strategy=strategy, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


__all__ = [
    "ChunkConfig",
    "RecursiveChunker",
    "TOKENIZER_NAME",
    "build_chunk_config",
    "count_tokens",
]
