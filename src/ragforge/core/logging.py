"""Structured logging configuration with secret redaction."""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import UTC, datetime

from ragforge.core.config import Settings

_CONFIGURED = False

_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}"),
    re.compile(r"(?i)(x-api-key\s*[:=]\s*)\S+"),
    re.compile(r"(?i)(api[_-]?key\s*[:=]\s*)[^\s,;]+"),
    re.compile(r"(?i)(password\s*[:=]\s*)[^\s,;]+"),
    re.compile(r"(postgres(?:ql)?(?:\+\w+)?://[^:\s]+:)[^@\s]+(@)"),
]


def redact(text: str) -> str:
    """Mask common credential shapes before text reaches logs."""
    result = text
    for pattern in _SECRET_PATTERNS:
        if pattern.groups == 2:
            result = pattern.sub(r"\1***\2", result)
        elif pattern.groups == 1:
            result = pattern.sub(r"\1***", result)
        else:
            result = pattern.sub("***", result)
    return result


class RedactingFormatter(logging.Formatter):
    """Plain-text formatter that redacts secrets from the final message."""

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


class JsonFormatter(logging.Formatter):
    """Minimal structured JSON log formatter."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact(record.getMessage()),
        }
        for key in ("request_id", "method", "path", "status_code", "duration_ms"):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        if record.exc_info:
            payload["exception"] = redact(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


def configure_logging(settings: Settings, *, force: bool = False) -> None:
    """Configure root logging once per process (or again when forced in tests)."""
    global _CONFIGURED
    if _CONFIGURED and not force:
        return

    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    if settings.log_format == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(RedactingFormatter("%(asctime)s %(levelname)s %(name)s %(message)s"))

    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(max(level, logging.WARNING))
    # Uvicorn installs its own handlers with propagate=False; reuse our
    # redacting/JSON formatter there so those records are not left unredacted.
    for uvicorn_logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        for existing_handler in logging.getLogger(uvicorn_logger_name).handlers:
            existing_handler.setFormatter(handler.formatter)
    # Uvicorn's access log includes raw query strings (which may carry tokens or
    # sensitive search text). Our RequestContextMiddleware logs the sanitized
    # path/status/duration instead, so disable uvicorn's duplicate access logger.
    logging.getLogger("uvicorn.access").disabled = True
    _CONFIGURED = True
