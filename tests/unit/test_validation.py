from __future__ import annotations

import csv
import threading

import pytest

from ragforge.core.errors import (
    AppValidationError,
    BadRequestError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
)
from ragforge.ingestion.validation import (
    bounded_csv_field_size,
    sanitize_filename,
    validate_upload,
)
from tests.conftest import make_settings
from tests.samples import make_docx, make_zip


def test_sanitize_filename_strips_paths_and_controls() -> None:
    assert sanitize_filename("../../etc/passwd.txt") == "passwd.txt"
    assert sanitize_filename(r"..\..\win.ini.txt") == "win.ini.txt"
    assert sanitize_filename("C:\\Windows\\System32\\report.pdf") == "report.pdf"
    assert sanitize_filename("  my\x00file\u202e.txt  ") == "myfile.txt"
    assert sanitize_filename("a" * 300 + ".txt").endswith(".txt")
    assert len(sanitize_filename("a" * 300 + ".txt")) <= 255
    with pytest.raises(BadRequestError):
        sanitize_filename("")
    with pytest.raises(BadRequestError):
        sanitize_filename("..\\..\\")
    with pytest.raises(BadRequestError):
        sanitize_filename("CON.txt")
    with pytest.raises(BadRequestError):
        sanitize_filename("NUL")


def test_validate_accepts_supported_text_formats() -> None:
    settings = make_settings()
    txt = validate_upload(b"Hello RAGForge", "notes.txt", settings=settings)
    assert txt.extension == ".txt" and txt.content_type == "text/plain"
    assert len(txt.checksum_sha256) == 64
    md = validate_upload(b"# Title\n\nBody", "doc.md", settings=settings)
    assert md.content_type == "text/markdown"
    html = validate_upload(b"<html><body><p>hi</p></body></html>", "a.html", settings=settings)
    assert html.content_type == "text/html"
    csv = validate_upload(b"a,b\n1,2\n", "data.csv", settings=settings)
    assert csv.content_type == "text/csv"


def test_validate_rejects_unsupported_and_spoofed_types() -> None:
    settings = make_settings()
    with pytest.raises(UnsupportedMediaTypeError):
        validate_upload(b"hello", "script.exe", settings=settings)
    with pytest.raises(UnsupportedMediaTypeError):
        validate_upload(b"hello", "noextension", settings=settings)
    with pytest.raises(UnsupportedMediaTypeError):
        validate_upload(b"not a pdf", "fake.pdf", settings=settings)
    with pytest.raises(UnsupportedMediaTypeError):
        validate_upload(b"plain text", "fake.docx", settings=settings)
    with pytest.raises(UnsupportedMediaTypeError):
        validate_upload(b"plain text without tags", "fake.html", settings=settings)
    with pytest.raises(UnsupportedMediaTypeError):
        validate_upload(b"\xff\xfe\xfd", "bad.txt", settings=settings)
    with pytest.raises(BadRequestError):
        validate_upload(b"hello\x00world", "nul.txt", settings=settings)


def test_validate_rejects_empty_and_oversized() -> None:
    settings = make_settings(max_upload_bytes=1024)
    with pytest.raises(BadRequestError):
        validate_upload(b"", "empty.txt", settings=settings)
    with pytest.raises(BadRequestError):
        validate_upload(b"   \n\t ", "whitespace.txt", settings=settings)
    with pytest.raises(PayloadTooLargeError):
        validate_upload(b"a" * 1025, "big.txt", settings=settings)
    boundary = validate_upload(b"a" * 1024, "ok.txt", settings=settings)
    assert boundary.size_bytes == 1024


def test_validate_docx_accepts_generated_document_and_rejects_unsafe_zips() -> None:
    settings = make_settings(max_docx_uncompressed_bytes=1_000_000, max_docx_entries=50)
    good = make_docx()
    validated = validate_upload(good, "good.docx", settings=settings)
    assert validated.extension == ".docx"

    bomb = make_zip(
        {
            "[Content_Types].xml": b"<Types/>",
            "word/document.xml": b"0" * 1_100_000,
        }
    )
    with pytest.raises(AppValidationError):
        validate_upload(bomb, "bomb.docx", settings=settings)

    traversal = make_zip(
        {
            "[Content_Types].xml": b"<Types/>",
            "word/document.xml": b"<w:document/>",
            "../evil.txt": b"x",
        }
    )
    with pytest.raises(AppValidationError):
        validate_upload(traversal, "traversal.docx", settings=settings)

    macro = make_zip(
        {
            "[Content_Types].xml": b"<Types/>",
            "word/document.xml": b"<w:document/>",
            "word/vbaProject.bin": b"macro",
        }
    )
    with pytest.raises(UnsupportedMediaTypeError):
        validate_upload(macro, "macro.docx", settings=settings)

    too_many = make_zip(
        {
            "[Content_Types].xml": b"<Types/>",
            "word/document.xml": b"<w:document/>",
            **{f"extra/{i}.xml": b"x" for i in range(60)},
        }
    )
    with pytest.raises(AppValidationError):
        validate_upload(too_many, "many.docx", settings=settings)


def test_validate_csv_limits() -> None:
    settings = make_settings(max_csv_rows=3)
    ok = validate_upload(b"a,b\n1,2\n3,4\n", "ok.csv", settings=settings)
    assert ok.size_bytes > 0
    with pytest.raises(PayloadTooLargeError):
        validate_upload(b"a,b\n1,2\n3,4\n5,6\n", "big.csv", settings=settings)


def test_validate_csv_rejects_oversized_field_and_restores_limit() -> None:
    original = csv.field_size_limit()
    settings = make_settings(max_csv_field_chars=100)
    with pytest.raises(AppValidationError, match="CSV file is malformed"):
        validate_upload(b"a,b\n" + b"x" * 200 + b",2\n", "wide.csv", settings=settings)
    assert csv.field_size_limit() == original

    # Exceptions raised inside the context also restore the process limit.
    with pytest.raises(RuntimeError), bounded_csv_field_size(5):
        assert csv.field_size_limit() == 5
        raise RuntimeError("boom")
    assert csv.field_size_limit() == original


def test_bounded_csv_field_size_is_serialized_across_threads() -> None:
    original = csv.field_size_limit()
    errors: list[BaseException] = []

    def worker(limit: int) -> None:
        try:
            for _ in range(50):
                with bounded_csv_field_size(limit):
                    if csv.field_size_limit() != limit:
                        raise AssertionError("CSV field limit leaked between threads")
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=(100,)),
        threading.Thread(target=worker, args=(200,)),
        threading.Thread(target=worker, args=(300,)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert csv.field_size_limit() == original
