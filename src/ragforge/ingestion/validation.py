"""Upload filename sanitization and content validation."""

from __future__ import annotations

import csv
import hashlib
import io
import re
import threading
import unicodedata
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from bs4 import BeautifulSoup

from ragforge.core.config import Settings
from ragforge.core.errors import (
    AppValidationError,
    BadRequestError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
)

_CSV_FIELD_LIMIT_LOCK = threading.Lock()


@contextmanager
def bounded_csv_field_size(limit: int) -> Iterator[None]:
    """Set the process-global CSV field limit temporarily under a lock.

    ``csv.field_size_limit`` is process-wide, so concurrent validation/parsing
    must serialize save/set/restore or requests can corrupt each other's limit.
    """
    with _CSV_FIELD_LIMIT_LOCK:
        old_limit = csv.field_size_limit()
        try:
            csv.field_size_limit(limit)
            yield
        finally:
            csv.field_size_limit(old_limit)


ALLOWED_EXTENSIONS: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".html": "text/html",
    ".htm": "text/html",
    ".csv": "text/csv",
}

_RESERVED_WINDOWS_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
_TAG_RE = re.compile(r"<[a-zA-Z!/][^>]*>")


@dataclass(frozen=True, slots=True)
class ValidatedUpload:
    filename: str
    extension: str
    content_type: str
    size_bytes: int
    checksum_sha256: str


def sanitize_filename(filename: str | None) -> str:
    raw = filename or ""
    # Treat both POSIX and Windows separators as path separators; keep basename only.
    name = raw.replace("\\", "/").split("/")[-1]
    name = unicodedata.normalize("NFC", name)
    name = "".join(
        ch for ch in name if ch not in ("\x00",) and unicodedata.category(ch) not in ("Cc", "Cf")
    )
    name = re.sub(r"\s+", " ", name).strip().rstrip(". ")
    if not name:
        raise BadRequestError("A filename is required")
    stem = name.rsplit(".", 1)[0].strip() if "." in name else name
    if stem.upper() in _RESERVED_WINDOWS_NAMES:
        raise BadRequestError("Invalid filename")
    if len(name) > 255:
        suffix = "." + name.rsplit(".", 1)[1] if "." in name else ""
        name = name[: 255 - len(suffix)].rstrip(". ") + suffix
    return name


def _decode_utf8(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise UnsupportedMediaTypeError("Text file is not valid UTF-8") from exc


def _validate_docx(data: bytes, settings: Settings) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            infos = archive.infolist()
            if len(infos) > settings.max_docx_entries:
                raise AppValidationError("DOCX exceeds maximum number of archive entries")
            total_uncompressed = 0
            total_compressed = 0
            names: set[str] = set()
            for info in infos:
                normalized = info.filename.replace("\\", "/")
                if normalized.startswith("/") or ".." in normalized.split("/"):
                    raise AppValidationError("DOCX contains an unsafe archive path")
                if normalized.lower().endswith("vbaproject.bin"):
                    raise UnsupportedMediaTypeError("Macro-enabled documents are not supported")
                names.add(normalized)
                total_uncompressed += info.file_size
                total_compressed += info.compress_size
            if total_uncompressed > settings.max_docx_uncompressed_bytes:
                raise AppValidationError("DOCX exceeds maximum uncompressed size")
            if (
                total_uncompressed > 5 * 1024 * 1024
                and total_uncompressed > max(total_compressed, 1) * 100
            ):
                raise AppValidationError("DOCX compression ratio exceeds safety limit")
            if "[Content_Types].xml" not in names or "word/document.xml" not in names:
                raise UnsupportedMediaTypeError("File is not a valid DOCX document")
    except zipfile.BadZipFile as exc:
        raise UnsupportedMediaTypeError("File is not a valid DOCX document") from exc


def _validate_content(extension: str, data: bytes, settings: Settings) -> None:
    if extension == ".pdf":
        if b"%PDF-" not in data[:1024]:
            raise UnsupportedMediaTypeError("File contents do not match PDF type")
        return
    if extension == ".docx":
        if not data.startswith(b"PK\x03\x04"):
            raise UnsupportedMediaTypeError("File contents do not match DOCX type")
        _validate_docx(data, settings)
        return

    text = _decode_utf8(data)
    if "\x00" in text:
        raise BadRequestError("Binary content is not allowed in text files")
    if not text.strip():
        raise BadRequestError("Uploaded file contains no text")

    if extension in (".html", ".htm"):
        if not _TAG_RE.search(text):
            raise UnsupportedMediaTypeError("File does not contain HTML markup")
        soup = BeautifulSoup(text, "html.parser")
        if soup.find() is None:
            raise UnsupportedMediaTypeError("File does not contain valid HTML")
        return
    if extension == ".csv":
        try:
            with bounded_csv_field_size(settings.max_csv_field_chars):
                reader = csv.reader(io.StringIO(text))
                rows = 0
                for _ in reader:
                    rows += 1
                    if rows > settings.max_csv_rows:
                        raise PayloadTooLargeError("CSV exceeds maximum row count")
        except (csv.Error, OverflowError) as exc:
            raise AppValidationError("CSV file is malformed or exceeds size limits") from exc
        if rows == 0:
            raise BadRequestError("CSV file is empty")
        return
    # TXT / Markdown accepted as valid UTF-8 text with non-whitespace content.


def validate_upload(data: bytes, filename: str | None, *, settings: Settings) -> ValidatedUpload:
    safe_name = sanitize_filename(filename)
    extension = "." + safe_name.rsplit(".", 1)[1].lower() if "." in safe_name else ""
    if extension not in ALLOWED_EXTENSIONS:
        raise UnsupportedMediaTypeError("Unsupported file type")
    if not data:
        raise BadRequestError("Uploaded file is empty")
    if len(data) > settings.max_upload_bytes:
        raise PayloadTooLargeError("Uploaded file exceeds the size limit")
    _validate_content(extension, data, settings)
    return ValidatedUpload(
        filename=safe_name,
        extension=extension,
        content_type=ALLOWED_EXTENSIONS[extension],
        size_bytes=len(data),
        checksum_sha256=hashlib.sha256(data).hexdigest(),
    )
