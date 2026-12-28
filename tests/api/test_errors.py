from __future__ import annotations

from fastapi.testclient import TestClient
from pydantic import BaseModel

from ragforge.core.errors import NotFoundError
from tests.conftest import make_settings


class EchoBody(BaseModel):
    top_k: int


def test_domain_error_envelope(make_app) -> None:
    app = make_app()

    @app.get("/api/v1/_boom_not_found")
    def boom_not_found() -> None:
        raise NotFoundError("Document not found")

    @app.get("/api/v1/_boom_unexpected")
    def boom_unexpected() -> None:
        raise RuntimeError("database password=supersecret at D:\\secret\\path.py")

    client = TestClient(app, raise_server_exceptions=False)

    not_found = client.get("/api/v1/_boom_not_found", headers={"X-Request-ID": "req-1"})
    assert not_found.status_code == 404
    body = not_found.json()
    assert body["error"]["code"] == "not_found"
    assert body["error"]["message"] == "Document not found"
    assert body["error"]["request_id"] == "req-1"

    server_error = client.get("/api/v1/_boom_unexpected")
    assert server_error.status_code == 500
    error = server_error.json()["error"]
    assert error["code"] == "internal_error"
    assert error["message"] == "Internal server error"
    assert error["request_id"] == server_error.headers["x-request-id"]
    text = server_error.text
    assert "Traceback" not in text
    assert "supersecret" not in text
    assert "D:\\secret" not in text


def test_validation_error_does_not_echo_input(make_app) -> None:
    app = make_app()

    @app.post("/api/v1/_echo")
    def echo(body: EchoBody) -> dict[str, int]:
        return {"top_k": body.top_k}

    response = TestClient(app).post(
        "/api/v1/_echo", json={"top_k": "not-an-int-secret-document-text"}
    )
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert "not-an-int-secret-document-text" not in response.text
    assert error["details"][0]["loc"] == "body.top_k"


def test_unknown_route_returns_error_envelope(make_app) -> None:
    app = make_app()
    response = TestClient(app).get("/api/v1/does-not-exist")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_openapi_and_docs_available_in_dev(make_app) -> None:
    app = make_app(local_settings=make_settings(environment="development"))
    client = TestClient(app)
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert schema["info"]["title"] == "RAGForge"
    assert "/health" in schema["paths"]
    assert "/ready" in schema["paths"]


def test_openapi_disabled_in_production_by_default(make_app) -> None:
    app = make_app(local_settings=make_settings(environment="production", api_key="secret"))
    client = TestClient(app)
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404


def test_root_endpoint(make_app) -> None:
    response = TestClient(make_app()).get("/")
    assert response.status_code == 200
    assert response.json()["service"] == "RAGForge"
