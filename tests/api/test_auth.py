from __future__ import annotations

from fastapi import Depends
from fastapi.testclient import TestClient

from ragforge.api.deps import require_api_key


def _app_with_protected_route(make_app, **settings_overrides):
    app = make_app(local_settings=make_app_settings(**settings_overrides))

    @app.get("/api/v1/_protected", dependencies=[Depends(require_api_key)])
    def protected() -> dict[str, bool]:
        return {"ok": True}

    return app


def make_app_settings(**overrides):
    from tests.conftest import make_settings

    return make_settings(**overrides)


def test_no_api_key_configured_allows_access(make_app) -> None:
    app = _app_with_protected_route(make_app)
    response = TestClient(app).get("/api/v1/_protected")
    assert response.status_code == 200
    assert response.json() == {"ok": True}


def test_api_key_required_when_configured(make_app) -> None:
    app = _app_with_protected_route(make_app, api_key="secret-key")
    client = TestClient(app)

    missing = client.get("/api/v1/_protected")
    assert missing.status_code == 401
    body = missing.json()
    assert body["error"]["code"] == "authentication_required"
    assert body["error"]["request_id"]

    wrong = client.get("/api/v1/_protected", headers={"X-API-Key": "wrong"})
    assert wrong.status_code == 401

    ok_header = client.get("/api/v1/_protected", headers={"X-API-Key": "secret-key"})
    assert ok_header.status_code == 200

    ok_bearer = client.get("/api/v1/_protected", headers={"Authorization": "Bearer secret-key"})
    assert ok_bearer.status_code == 200


def test_health_remains_public_when_api_key_configured(make_app) -> None:
    app = _app_with_protected_route(make_app, api_key="secret-key")
    response = TestClient(app).get("/health")
    assert response.status_code == 200


def test_non_ascii_api_key_input_does_not_error(make_app) -> None:
    # Non-ASCII header input used to raise TypeError from hmac.compare_digest(str, str).
    app = _app_with_protected_route(make_app, api_key="secret-key")
    client = TestClient(app)
    non_ascii_header = client.get(
        "/api/v1/_protected",
        headers=[(b"x-api-key", "sécret-other".encode("latin-1"))],
    )
    assert non_ascii_header.status_code == 401
    assert non_ascii_header.json()["error"]["code"] == "authentication_required"


def test_non_ascii_configured_api_key_is_rejected() -> None:
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="ASCII"):
        make_app_settings(api_key="sécret-key")
