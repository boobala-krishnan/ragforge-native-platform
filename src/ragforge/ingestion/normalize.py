"""Conservative text normalization that preserves paragraphs, lists, and code."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

from ragforge.ingestion.types import ParsedBlock

_NEWLINE_RUN = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Normalize line endings/Unicode/control chars without flattening layout."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    text = "".join(
        ch for ch in text if ch in ("\n", "\t") or unicodedata.category(ch) not in ("Cc", "Cf")
    )
    lines = [line.rstrip(" \t") for line in text.split("\n")]
    text = "\n".join(lines)
    text = _NEWLINE_RUN.sub("\n\n", text)
    return text.strip()


def normalize_blocks(blocks: Iterable[ParsedBlock]) -> list[ParsedBlock]:
    normalized: list[ParsedBlock] = []
    for block in blocks:
        text = normalize_text(block.text)
        if not text:
            continue
        normalized.append(
            ParsedBlock(
                text=text,
                page=block.page,
                heading_path=tuple(normalize_text(h) for h in block.heading_path if h.strip()),
                kind=block.kind,
                metadata=dict(block.metadata),
            )
        )
    return normalized
