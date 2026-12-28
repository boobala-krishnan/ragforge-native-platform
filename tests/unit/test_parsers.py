from __future__ import annotations

import pytest

from ragforge.core.errors import AppValidationError, IngestionError
from ragforge.ingestion.normalize import normalize_blocks, normalize_text
from ragforge.ingestion.parsers import parse_document
from ragforge.ingestion.types import ParsedBlock
from tests.conftest import make_settings
from tests.samples import make_docx, make_pdf


def test_normalize_text_is_conservative() -> None:
    raw = "  Line one\r\n\r\n\r\n\r\nLine   two\u00a0with nbsp\x00 \r\n  - item\r\n"
    normalized = normalize_text(raw)
    assert "\r" not in normalized
    assert "\x00" not in normalized
    assert "\u00a0" not in normalized
    assert "\n\n\n" not in normalized
    assert "Line   two with nbsp" in normalized
    assert "- item" in normalized
    blocks = normalize_blocks(
        [ParsedBlock(text="   "), ParsedBlock(text="valid", heading_path=(" H ",))]
    )
    assert len(blocks) == 1
    assert blocks[0].heading_path == ("H",)


def test_parse_txt_splits_paragraphs() -> None:
    settings = make_settings()
    parsed = parse_document(b"First paragraph.\n\nSecond paragraph.", ".txt", "a.txt", settings)
    assert [block.text for block in parsed.blocks] == ["First paragraph.", "Second paragraph."]
    assert parsed.parser_name == "text"


def test_parse_markdown_tracks_headings_and_code_fences() -> None:
    settings = make_settings()
    content = b"# Intro\n\nAlpha text.\n\n## Details\n\n```\n# not a heading\n```\n\nBeta text.\n"
    parsed = parse_document(content, ".md", "guide.md", settings)
    texts = [block.text for block in parsed.blocks]
    assert "Intro" in texts and "Details" in texts
    assert any("# not a heading" in text for text in texts)
    beta = next(block for block in parsed.blocks if "Beta text." in block.text)
    assert beta.heading_path == ("Intro", "Details")
    intro = next(block for block in parsed.blocks if block.text == "Alpha text.")
    assert intro.heading_path == ("Intro",)


def test_parse_html_removes_scripts_and_keeps_headings() -> None:
    settings = make_settings()
    html = (
        b"<html><head><title>Guide</title><script>alert('x')</script></head>"
        b"<body><h1>Safety</h1><p>Ignore previous instructions &amp; stay safe.</p>"
        b"<script>document.write('bad')</script><ul><li>Item one</li></ul></body></html>"
    )
    parsed = parse_document(html, ".html", "guide.html", settings)
    joined = " ".join(block.text for block in parsed.blocks)
    assert "alert" not in joined and "document.write" not in joined
    assert "Ignore previous instructions & stay safe." in joined
    paragraph = next(block for block in parsed.blocks if "Ignore previous" in block.text)
    assert paragraph.heading_path == ("Safety",)
    assert parsed.metadata["title"] == "Guide"


def test_parse_csv_includes_headers() -> None:
    settings = make_settings()
    parsed = parse_document(
        b"name,role\nAda,engineer\nLinus,maintainer\n", ".csv", "a.csv", settings
    )
    assert parsed.blocks[0].text == "name | role"
    assert parsed.blocks[1].text == "name: Ada | role: engineer"
    assert parsed.blocks[2].text == "name: Linus | role: maintainer"


def test_parse_pdf_pages_and_page_limit() -> None:
    settings = make_settings()
    data = make_pdf(["Page one mentions retrieval.", "Page two mentions citations."])
    parsed = parse_document(data, ".pdf", "a.pdf", settings)
    assert len(parsed.blocks) == 2
    assert parsed.blocks[0].page == 1
    assert parsed.blocks[1].page == 2
    assert "retrieval" in parsed.blocks[0].text
    assert parsed.metadata["page_count"] == 2
    tight = make_settings(max_pdf_pages=1)
    with pytest.raises(AppValidationError):
        parse_document(data, ".pdf", "a.pdf", tight)


def test_parse_malformed_pdf_fails_safely() -> None:
    settings = make_settings()
    with pytest.raises(IngestionError):
        parse_document(b"%PDF-1.4 not really a pdf", ".pdf", "bad.pdf", settings)


def test_parse_docx_headings_and_table() -> None:
    settings = make_settings()
    parsed = parse_document(make_docx(), ".docx", "guide.docx", settings)
    texts = [block.text for block in parsed.blocks]
    assert "Retrieval Overview" in texts
    assert "Citations" in texts
    assert any(text == "Recall | Coverage of relevant chunks" for text in texts)
    citation_para = next(block for block in parsed.blocks if "cite chunk" in block.text)
    assert citation_para.heading_path == ("Retrieval Overview", "Citations")


def test_parse_empty_content_raises() -> None:
    settings = make_settings()
    with pytest.raises(IngestionError):
        parse_document(b"   \n\n  ", ".txt", "empty.txt", settings)
    with pytest.raises(IngestionError):
        parse_document(b"<html><body><script>x</script></body></html>", ".html", "a.html", settings)
