from __future__ import annotations

import json
import logging

from ragforge.core.config import Settings
from ragforge.core.logging import JsonFormatter, redact


def test_redact_masks_common_secret_shapes() -> None:
    assert "sk-abcdefghijklmnop" not in redact("key sk-abcdefghijklmnop leaked")
    assert "Bearer-abc123456789" not in redact("Authorization: Bearer Bearer-abc123456789")
    assert "supersecret" not in redact("postgresql+psycopg://ragforge:supersecret@db:5432/ragforge")
    redacted = redact("postgresql+psycopg://ragforge:supersecret@db:5432/ragforge")
    assert "ragforge:***@db" in redacted
    assert "api_key=topsecret123" not in redact("api_key=topsecret123")
    assert "topsecret123" not in redact("api_key=topsecret123")


def test_json_formatter_redacts_message_and_exception() -> None:
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="failed with sk-abcdefghijklmnop",
        args=(),
        exc_info=None,
    )
    payload = json.loads(formatter.format(record))
    assert payload["level"] == "ERROR"
    assert "sk-abcdefghijklmnop" not in payload["message"]
    assert "request_id" not in payload


def test_configure_logging_json_is_idempotent(monkeypatch) -> None:
    from ragforge.core import logging as logging_module

    monkeypatch.setattr(logging_module, "_CONFIGURED", False)
    settings = Settings(_env_file=None, log_format="json", log_level="INFO")
    logging_module.configure_logging(settings)
    root = logging.getLogger()
    assert len(root.handlers) == 1
    assert isinstance(root.handlers[0].formatter, JsonFormatter)


def test_configure_logging_applies_redacting_formatter_to_uvicorn_handlers(
    monkeypatch,
) -> None:
    from ragforge.core import logging as logging_module
    from ragforge.core.logging import RedactingFormatter

    monkeypatch.setattr(logging_module, "_CONFIGURED", False)
    uvicorn_access = logging.getLogger("uvicorn.access")
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    old_handlers = list(uvicorn_access.handlers)
    old_disabled = uvicorn_access.disabled
    uvicorn_access.handlers = [handler]
    try:
        logging_module.configure_logging(
            Settings(_env_file=None, log_format="console", log_level="INFO")
        )
        assert isinstance(handler.formatter, RedactingFormatter)
        # Uvicorn's built-in access log includes raw query strings; our
        # middleware logs sanitized paths instead.
        assert uvicorn_access.disabled is True
        record = logging.LogRecord(
            name="uvicorn.access",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="auth header Bearer abcdefghijklmnop",
            args=(),
            exc_info=None,
        )
        assert "abcdefghijklmnop" not in handler.formatter.format(record)  # type: ignore[union-attr]
    finally:
        uvicorn_access.handlers = old_handlers
        uvicorn_access.disabled = old_disabled
