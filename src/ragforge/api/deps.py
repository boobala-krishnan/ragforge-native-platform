"""FastAPI dependency providers and optional API-key authentication."""

from __future__ import annotations

import hmac
from collections.abc import Iterator

from fastapi import Depends, Request

from ragforge.core.config import Settings
from ragforge.core.errors import AuthenticationError
from ragforge.db.provider import RepositoryProvider
from ragforge.db.repository import Repository


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_repo_provider(request: Request) -> RepositoryProvider:
    return request.app.state.repo_provider


def get_repository(
    provider: RepositoryProvider = Depends(get_repo_provider),
) -> Iterator[Repository]:
    with provider.session() as repository:
        yield repository


def _presented_api_keys(request: Request) -> list[str]:
    keys: list[str] = []
    header_key = request.headers.get("x-api-key")
    if header_key:
        keys.append(header_key)
    authorization = request.headers.get("authorization")
    if authorization and authorization.lower().startswith("bearer "):
        keys.append(authorization[7:].strip())
    return keys


def require_api_key(
    request: Request,
    settings: Settings = Depends(get_app_settings),
) -> None:
    """Enforce the optional shared API key on /api/v1 routes.

    This is client authentication, not user authorization or multi-tenancy.
    Health endpoints are registered outside /api/v1 and remain public.
    """
    configured = settings.api_key
    if configured is None:
        return
    expected = configured.get_secret_value().encode("utf-8")
    presented = _presented_api_keys(request)
    # Compare bytes: hmac.compare_digest raises TypeError on non-ASCII str.
    # Configured keys are validated ASCII; non-ASCII header values just fail.
    if not any(hmac.compare_digest(candidate.encode("utf-8"), expected) for candidate in presented):
        raise AuthenticationError("A valid API key is required")
