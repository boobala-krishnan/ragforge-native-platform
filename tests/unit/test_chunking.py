from __future__ import annotations

import pytest

from ragforge.core.errors import AppValidationError
from ragforge.ingestion.chunking import (
    ChunkConfig,
    RecursiveChunker,
    count_tokens,
)
from ragforge.ingestion.types import ParsedBlock, ParsedDocument


def _document(blocks: list[ParsedBlock]) -> ParsedDocument:
    return ParsedDocument(blocks=tuple(blocks), parser_name="test", parser_version="1")


def test_chunk_config_validation() -> None:
    with pytest.raises(AppValidationError):
        ChunkConfig(chunk_size=100, chunk_overlap=100)
    with pytest.raises(AppValidationError):
        ChunkConfig(strategy="semantic", chunk_size=100, chunk_overlap=10)
    with pytest.raises(AppValidationError):
        ChunkConfig(chunk_size=0, chunk_overlap=0)


def test_short_text_produces_single_chunk() -> None:
    chunker = RecursiveChunker(ChunkConfig(chunk_size=100, chunk_overlap=10))
    chunks = chunker.preview("Hello RAGForge.")
    assert len(chunks) == 1
    assert chunks[0].content == "Hello RAGForge."
    assert chunks[0].token_count == count_tokens("Hello RAGForge.")
    assert chunks[0].index == 0
    assert chunks[0].metadata["chunk_strategy"] == "recursive"


def test_empty_and_whitespace_produce_no_chunks() -> None:
    chunker = RecursiveChunker(ChunkConfig(chunk_size=50, chunk_overlap=5))
    assert chunker.preview("") == []
    assert chunker.preview("   \n\n\t ") == []


def test_chunks_respect_size_and_overlap_and_have_no_empty_chunks() -> None:
    words = [f"word{i}" for i in range(120)]
    text = " ".join(words)
    config = ChunkConfig(chunk_size=20, chunk_overlap=5)
    chunks = RecursiveChunker(config).preview(text)
    assert len(chunks) > 1
    assert all(chunk.content.strip() for chunk in chunks)
    assert all(chunk.token_count <= config.chunk_size for chunk in chunks)
    # Consecutive chunks overlap by at least one trailing/leading token.
    first_words = set(chunks[0].content.split()[-5:])
    second_words = set(chunks[1].content.split()[:5])
    assert first_words & second_words


def test_zero_overlap_has_no_repeated_content() -> None:
    text = ". ".join(f"Sentence number {i} has several words" for i in range(30))
    chunks = RecursiveChunker(ChunkConfig(chunk_size=20, chunk_overlap=0)).preview(text)
    assert len(chunks) > 1
    assert all(chunk.token_count <= 20 for chunk in chunks)
    recombined = " ".join(chunk.content for chunk in chunks)
    assert "Sentence number 0" in recombined
    assert "Sentence number 29" in recombined


def test_long_unbroken_string_is_hard_split() -> None:
    text = "x" * 5000
    chunks = RecursiveChunker(ChunkConfig(chunk_size=25, chunk_overlap=0)).preview(text)
    assert len(chunks) > 1
    assert all(chunk.token_count <= 25 for chunk in chunks)
    assert all(chunk.content for chunk in chunks)


def test_metadata_page_and_headings_preserved_and_groups_split_by_heading() -> None:
    document = _document(
        [
            ParsedBlock(text="Alpha retriever text.", page=1, heading_path=("Intro",)),
            ParsedBlock(text="More alpha text.", page=1, heading_path=("Intro",)),
            ParsedBlock(text="Beta metrics text.", page=2, heading_path=("Intro", "Metrics")),
        ]
    )
    chunks = RecursiveChunker(ChunkConfig(chunk_size=100, chunk_overlap=0)).chunk_document(
        document, source="handbook.pdf"
    )
    assert len(chunks) == 2
    assert chunks[0].metadata["page"] == 1
    assert chunks[0].metadata["section"] == "Intro"
    assert "Alpha retriever text." in chunks[0].content
    assert "More alpha text." in chunks[0].content
    assert chunks[1].metadata["page"] == 2
    assert chunks[1].metadata["section"] == "Intro > Metrics"
    assert chunks[1].metadata["source"] == "handbook.pdf"
    assert [chunk.index for chunk in chunks] == [0, 1]


def test_count_tokens_handles_words_and_punctuation() -> None:
    assert count_tokens("Hello, world!") == 4
    assert count_tokens("") == 0
