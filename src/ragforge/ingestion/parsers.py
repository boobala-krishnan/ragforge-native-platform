"""Safe parsers for PDF, DOCX, TXT, Markdown, HTML, and CSV."""

from __future__ import annotations

import csv
import io
import re
from typing import Any

from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

from ragforge.core.config import Settings
from ragforge.core.errors import AppValidationError, IngestionError
from ragforge.ingestion.normalize import normalize_blocks
from ragforge.ingestion.types import ParsedBlock, ParsedDocument
from ragforge.ingestion.validation import bounded_csv_field_size

PARSER_VERSION = "1.0"
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_WORD_HEADING_RE = re.compile(r"^Heading\s+(\d+)$", re.IGNORECASE)
_MAX_CSV_COLUMNS = 1000


def _check_char_limit(blocks: list[ParsedBlock], settings: Settings) -> None:
    total = sum(len(block.text) for block in blocks)
    if total > settings.max_document_chars:
        raise AppValidationError("Document exceeds maximum extracted text size")


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise IngestionError("File is not valid UTF-8 text") from exc


def _parse_txt(data: bytes) -> tuple[list[ParsedBlock], dict[str, Any]]:
    text = _decode(data)
    paragraphs = re.split(r"\n\s*\n", text)
    blocks = [
        ParsedBlock(text=paragraph, kind="paragraph")
        for paragraph in paragraphs
        if paragraph.strip()
    ]
    return blocks, {}


def _parse_markdown(data: bytes) -> tuple[list[ParsedBlock], dict[str, Any]]:
    text = _decode(data)
    blocks: list[ParsedBlock] = []
    headings: list[tuple[int, str]] = []
    buffer: list[str] = []
    in_code = False

    def flush() -> None:
        if buffer:
            content = "\n".join(buffer).strip()
            if content:
                blocks.append(
                    ParsedBlock(
                        text=content,
                        heading_path=tuple(title for _, title in headings),
                        kind="code" if in_code else "paragraph",
                    )
                )
            buffer.clear()

    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            buffer.append(line)
            in_code = not in_code
            if not in_code:
                flush()
            continue
        if not in_code:
            match = _HEADING_RE.match(line)
            if match:
                flush()
                level = len(match.group(1))
                title = match.group(2).strip()
                headings = [(lvl, name) for lvl, name in headings if lvl < level]
                headings.append((level, title))
                blocks.append(
                    ParsedBlock(
                        text=title,
                        heading_path=tuple(name for _, name in headings),
                        kind="heading",
                    )
                )
                continue
            if not line.strip():
                flush()
                continue
        buffer.append(line)
    flush()
    return blocks, {}


def _parse_html(data: bytes) -> tuple[list[ParsedBlock], dict[str, Any]]:
    text = _decode(data)
    soup = BeautifulSoup(text, "html.parser")
    for tag in soup(
        ["script", "style", "noscript", "template", "iframe", "object", "embed", "svg"]
    ):
        tag.decompose()
    title = soup.title.get_text(" ", strip=True) if soup.title else None
    headings: list[tuple[int, str]] = []
    blocks: list[ParsedBlock] = []
    selected_tags = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre", "blockquote", "tr"]
    for element in soup.find_all(selected_tags):
        if element.name and element.name.lower().startswith("h") and len(element.name) == 2:
            level = int(element.name[1])
            heading_text = " ".join(element.get_text(" ", strip=True).split())
            if not heading_text:
                continue
            headings = [(lvl, name) for lvl, name in headings if lvl < level]
            headings.append((level, heading_text))
            blocks.append(
                ParsedBlock(
                    text=heading_text,
                    heading_path=tuple(name for _, name in headings),
                    kind="heading",
                )
            )
            continue
        if element.name == "pre":
            content = element.get_text("\n", strip=True)
        else:
            content = " ".join(element.get_text(" ", strip=True).split())
        if content:
            blocks.append(
                ParsedBlock(
                    text=content,
                    heading_path=tuple(name for _, name in headings),
                    kind="table_row" if element.name == "tr" else "paragraph",
                )
            )
    if not blocks:
        body_text = soup.get_text("\n", strip=True)
        if body_text:
            blocks.append(ParsedBlock(text=body_text, kind="paragraph"))
    metadata: dict[str, Any] = {}
    if title:
        metadata["title"] = title[:512]
    return blocks, metadata


def _parse_csv(data: bytes, settings: Settings) -> tuple[list[ParsedBlock], dict[str, Any]]:
    text = _decode(data)
    blocks: list[ParsedBlock] = []
    try:
        with bounded_csv_field_size(settings.max_csv_field_chars):
            reader = csv.reader(io.StringIO(text))
            headers: list[str] | None = None
            row_count = 0
            for row in reader:
                row_count += 1
                if row_count > settings.max_csv_rows:
                    raise AppValidationError("CSV exceeds maximum row count")
                if len(row) > _MAX_CSV_COLUMNS:
                    raise AppValidationError("CSV exceeds maximum column count")
                cells = [cell.strip() for cell in row]
                if not any(cells):
                    continue
                if headers is None:
                    headers = cells
                    blocks.append(
                        ParsedBlock(
                            text=" | ".join(cells),
                            kind="table_header",
                            metadata={"row": row_count},
                        )
                    )
                    continue
                pairs = []
                for index, value in enumerate(cells):
                    if not value:
                        continue
                    header = (
                        headers[index]
                        if index < len(headers) and headers[index]
                        else f"col{index + 1}"
                    )
                    pairs.append(f"{header}: {value}")
                line = " | ".join(pairs) if pairs else " | ".join(cells)
                if line:
                    blocks.append(
                        ParsedBlock(
                            text=line,
                            kind="table_row",
                            metadata={"row": row_count},
                        )
                    )
    except (csv.Error, OverflowError) as exc:
        raise AppValidationError("CSV file is malformed or exceeds size limits") from exc
    return blocks, {"rows": row_count}


def _parse_pdf(data: bytes, settings: Settings) -> tuple[list[ParsedBlock], dict[str, Any]]:
    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
    except Exception as exc:  # noqa: BLE001 - parser errors mapped to safe message
        raise IngestionError("Failed to parse PDF document") from exc
    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
        except Exception as exc:  # noqa: BLE001
            raise AppValidationError("Encrypted PDFs are not supported") from exc
        if not decrypted:
            raise AppValidationError("Encrypted PDFs are not supported")
    if len(reader.pages) > settings.max_pdf_pages:
        raise AppValidationError("PDF exceeds maximum page count")
    blocks: list[ParsedBlock] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:  # noqa: BLE001
            raise IngestionError("Failed to extract text from PDF page") from exc
        if text.strip():
            blocks.append(
                ParsedBlock(
                    text=text,
                    page=page_number,
                    kind="paragraph",
                    metadata={"page": page_number},
                )
            )
        if sum(len(block.text) for block in blocks) > settings.max_document_chars:
            raise AppValidationError("Document exceeds maximum extracted text size")
    return blocks, {"page_count": len(reader.pages)}


def _parse_docx(data: bytes) -> tuple[list[ParsedBlock], dict[str, Any]]:
    try:
        document = DocxDocument(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001
        raise IngestionError("Failed to parse DOCX document") from exc
    blocks: list[ParsedBlock] = []
    headings: list[tuple[int, str]] = []

    def add_table(table: Table) -> None:
        for row in table.rows:
            cells = [" ".join(cell.text.split()) for cell in row.cells]
            if any(cells):
                blocks.append(
                    ParsedBlock(
                        text=" | ".join(cells),
                        heading_path=tuple(name for _, name in headings),
                        kind="table_row",
                    )
                )

    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            paragraph = Paragraph(child, document)
            text = " ".join(paragraph.text.split())
            if not text:
                continue
            style_name = paragraph.style.name if paragraph.style is not None else ""
            match = _WORD_HEADING_RE.match(style_name or "")
            level = int(match.group(1)) if match else (1 if style_name.lower() == "title" else 0)
            if level > 0:
                headings = [(lvl, name) for lvl, name in headings if lvl < level]
                headings.append((level, text))
                blocks.append(
                    ParsedBlock(
                        text=text,
                        heading_path=tuple(name for _, name in headings),
                        kind="heading",
                    )
                )
            else:
                blocks.append(
                    ParsedBlock(
                        text=text,
                        heading_path=tuple(name for _, name in headings),
                        kind="paragraph",
                    )
                )
        elif tag == "tbl":
            add_table(Table(child, document))
    return blocks, {}


def parse_document(
    data: bytes, extension: str, filename: str, settings: Settings
) -> ParsedDocument:
    ext = extension.lower()
    metadata: dict[str, Any] = {}
    if ext == ".pdf":
        blocks, metadata = _parse_pdf(data, settings)
        parser_name = "pypdf"
    elif ext == ".docx":
        blocks, metadata = _parse_docx(data)
        parser_name = "python-docx"
    elif ext in (".txt",):
        blocks, metadata = _parse_txt(data)
        parser_name = "text"
    elif ext in (".md", ".markdown"):
        blocks, metadata = _parse_markdown(data)
        parser_name = "markdown"
    elif ext in (".html", ".htm"):
        blocks, metadata = _parse_html(data)
        parser_name = "html"
    elif ext == ".csv":
        blocks, metadata = _parse_csv(data, settings)
        parser_name = "csv"
    else:
        raise AppValidationError("Unsupported file type")

    _check_char_limit(blocks, settings)
    blocks = normalize_blocks(blocks)
    if not blocks:
        raise IngestionError("No extractable text found in document")
    metadata["source_filename"] = filename
    return ParsedDocument(
        blocks=tuple(blocks),
        parser_name=parser_name,
        parser_version=PARSER_VERSION,
        metadata=metadata,
    )
