"""Application error hierarchy and helpers.

Errors carry a stable machine-readable code and an HTTP status. Internal
details (stack traces, filesystem paths, provider payloads) must never be
exposed to clients; unexpected exceptions are mapped to a generic 500.
"""

from __future__ import annotations

from typing import Any


class RAGForgeError(Exception):
    """Base class for expected application errors."""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
        details: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        # ``details`` is returned to API clients in the error envelope. Callers
        # must only put client-safe, already-redacted data here; never SQL,
        # provider payloads, filesystem paths, or credentials.
        self.details = details


class AppValidationError(RAGForgeError):
    status_code = 422
    code = "validation_error"


class BadRequestError(RAGForgeError):
    status_code = 400
    code = "bad_request"


class NotFoundError(RAGForgeError):
    status_code = 404
    code = "not_found"


class ConflictError(RAGForgeError):
    status_code = 409
    code = "conflict"


class UnsupportedMediaTypeError(RAGForgeError):
    status_code = 415
    code = "unsupported_media_type"


class PayloadTooLargeError(RAGForgeError):
    status_code = 413
    code = "payload_too_large"


class AuthenticationError(RAGForgeError):
    status_code = 401
    code = "authentication_required"


class RateLimitError(RAGForgeError):
    status_code = 429
    code = "rate_limited"


class ProviderError(RAGForgeError):
    """External embedding/LLM provider failure."""

    status_code = 502
    code = "provider_error"


class ProviderUnavailableError(ProviderError):
    status_code = 503
    code = "provider_unavailable"


class ProviderConfigurationError(RAGForgeError):
    status_code = 503
    code = "provider_not_configured"


class DatabaseUnavailableError(RAGForgeError):
    status_code = 503
    code = "database_unavailable"


class IngestionError(RAGForgeError):
    status_code = 422
    code = "ingestion_failed"


class EvaluationError(RAGForgeError):
    status_code = 422
    code = "evaluation_failed"
