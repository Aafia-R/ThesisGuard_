"""
Every error, of every kind, must use the same {"error": {...}} format and
must never leak submitted values, tokens or internal details.
"""

import logging

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.shared.exception_handlers import register_exception_handlers
from backend.shared.exceptions import UserAlreadyExistsError


def assert_error_envelope(response, status_code, code):
    assert response.status_code == status_code
    assert response.headers["content-type"].startswith("application/json")
    body = response.json()
    assert set(body) == {"error"}
    assert body["error"]["code"] == code
    assert body["error"]["request_id"] is None
    return body["error"]


@pytest.fixture
def mini_client():
    """A tiny separate app, so tests never add routes to the real one."""
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/app-error")
    def app_error():
        raise UserAlreadyExistsError()

    @app.get("/crash")
    def crash():
        raise RuntimeError("internal detail C:/secret/path")

    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def test_app_exception_returns_standard_json(mini_client):
    assert_error_envelope(mini_client.get("/app-error"), 409, "USER_ALREADY_EXISTS")


def test_unexpected_error_is_generic_but_logged(mini_client, caplog):
    with caplog.at_level(logging.ERROR, logger="backend"):
        response = mini_client.get("/crash")

    error = assert_error_envelope(response, 500, "INTERNAL_SERVER_ERROR")
    assert "secret" not in response.text
    assert "internal detail" not in error["message"]
    # A privacy-safe diagnostic is kept on the server side: the exception
    # type and where it happened, but never its message or a raw traceback.
    assert "builtins.RuntimeError at" in caplog.text and "in crash" in caplog.text
    assert "internal detail" not in caplog.text and "secret" not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


def test_validation_error_never_echoes_submitted_values(client):
    secret_password = "short7!"

    response = client.post(
        "/api/v1/auth/register",
        json={"email": "not-an-email", "password": secret_password}
    )

    error = assert_error_envelope(response, 422, "VALIDATION_ERROR")
    assert secret_password not in response.text
    assert "not-an-email" not in response.text
    assert {d["field"] for d in error["details"]} == {"body.email", "body.password"}


def test_malformed_json_uses_error_envelope(client):
    response = client.post(
        "/api/v1/auth/login",
        content=b"{not valid json",
        headers={"content-type": "application/json"}
    )

    assert_error_envelope(response, 422, "VALIDATION_ERROR")


def test_unknown_route_and_wrong_method_use_error_envelope(client):
    assert_error_envelope(client.get("/api/v1/does-not-exist"), 404, "NOT_FOUND")

    response = client.put("/api/v1/health")
    assert_error_envelope(response, 405, "METHOD_NOT_ALLOWED")
    assert "GET" in response.headers["allow"]
