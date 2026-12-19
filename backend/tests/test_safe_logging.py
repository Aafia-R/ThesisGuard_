"""
Privacy-safe logging: thesis text must never reach a log through an
exception message, a chained exception, SQL parameters or a raw traceback.
Each test raises errors that QUOTE confidential text and checks that the
logs keep the type and code locations but never the text.
"""

import logging
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import DBAPIError

from backend.database.connection import engine, immediate_engine, make_engine
from backend.modules.documents import processing_service
from backend.modules.documents.processors import pdf_processor
from backend.modules.retrieval import service as retrieval_service
from backend.modules.retrieval.chunking import ChunkingError
from backend.shared.exceptions import AppException
from backend.shared.safe_logging import describe_exception
from backend.tests.thesis_fixtures import VIVA

API = "/api/v1/documents"
SECRET = "CONFIDENTIAL thesis sentence about 42 interviewed nurses"
SECOND = "UNPUBLISHED result: accuracy rose to 97.3 percent"


@pytest.fixture(autouse=True)
def no_ocr(monkeypatch):
    monkeypatch.setattr(pdf_processor, "resolve_tesseract_cmd", lambda configured: None)


@pytest.fixture
def student(client):
    email = f"safelog_{uuid4().hex}@example.com"
    client.post("/api/v1/auth/register", json={"email": email, "password": "securepassword123"})
    token = client.post("/api/v1/auth/login", json={"email": email, "password": "securepassword123"}).json()
    return {"Authorization": f"Bearer {token['access_token']}"}


def chained_error():
    try:
        try:
            raise KeyError(SECOND)
        except KeyError as inner:
            raise ValueError(f"could not parse {SECRET!r}") from inner
    except ValueError as error:
        return error


def assert_clean(log_text, records):
    assert SECRET not in log_text and SECOND not in log_text
    assert "CONFIDENTIAL" not in log_text and "UNPUBLISHED" not in log_text
    assert all(record.exc_info is None for record in records)


# --- The helper -----------------------------------------------------------------------------------


def test_description_keeps_types_and_locations_but_no_messages_in_the_whole_chain():
    described = describe_exception(chained_error())
    assert SECRET not in described and SECOND not in described
    assert described.startswith("builtins.ValueError at backend/tests/test_safe_logging.py:")
    assert "| caused by builtins.KeyError at" in described and "in chained_error" in described


def test_implicit_context_is_followed_but_suppressed_context_is_not():
    try:
        try:
            raise KeyError(SECOND)
        except KeyError:
            raise ValueError(SECRET)                                         # implicit __context__
    except ValueError as error:
        assert "caused by builtins.KeyError" in describe_exception(error)
    try:
        try:
            raise KeyError(SECOND)
        except KeyError:
            raise ValueError(SECRET) from None
    except ValueError as error:
        assert "KeyError" not in describe_exception(error)


def test_messages_are_kept_only_for_our_own_content_free_types():
    assert "page 3: 5 eligible characters not covered" in describe_exception(
        ChunkingError("page 3: 5 eligible characters not covered"))
    assert "DOCUMENT_NOT_FOUND: Document not found." in describe_exception(
        AppException(code="DOCUMENT_NOT_FOUND", message="Document not found.", status_code=404))
    assert describe_exception(RuntimeError(SECRET)) == "builtins.RuntimeError"


def test_paths_never_include_the_home_folder():
    described = describe_exception(chained_error())
    assert "Users" not in described and "\\" not in described


def failing_statement(target_engine):
    with target_engine.connect() as connection:
        connection.execute(text("SELECT json(:value)"), {"value": SECRET})  # malformed JSON -> error


def test_every_application_engine_hides_statement_parameters(tmp_path):
    assert engine.hide_parameters and immediate_engine.hide_parameters
    with pytest.raises(DBAPIError) as caught:
        failing_statement(make_engine(f"sqlite:///{(tmp_path / 'x.db').as_posix()}"))
    assert SECRET not in str(caught.value) and "parameters hidden" in str(caught.value)


def test_database_errors_are_described_without_parameters_even_from_other_engines():
    with pytest.raises(DBAPIError) as caught:
        failing_statement(create_engine("sqlite://"))                        # parameters NOT hidden here
    assert SECRET in str(caught.value)                                       # the risk is real...
    described = describe_exception(caught.value)
    assert SECRET not in described                                           # ...and contained
    assert "malformed JSON" in described and "SQL: SELECT json(?)" in described


# --- The call sites, through the real application -----------------------------------------------------


def upload(client, headers):
    return client.post(f"{API}/upload", headers=headers,
                       files={"file": ("t.pdf", VIVA.pdf(), "application/pdf")}).json()["id"]


def test_structure_detection_failure_is_logged_safely(client, student, monkeypatch, caplog):
    def broken(*args, **kwargs):
        raise chained_error()

    monkeypatch.setattr(processing_service, "run_detection", broken)
    document_id = upload(client, student)
    with caplog.at_level(logging.DEBUG):
        response = client.post(f"{API}/{document_id}/process", headers=student)
    assert response.status_code == 200                                       # pages are kept
    assert_clean(caplog.text, caplog.records)
    assert "Structure detection failed" in caplog.text and "builtins.ValueError at" in caplog.text


def test_generic_processing_failure_with_a_database_error_is_logged_safely(client, student, monkeypatch, caplog):
    def failing_save(db, **kwargs):
        db.execute(text("SELECT json(:value)"), {"value": SECRET})           # a real driver error

    monkeypatch.setattr(processing_service, "save_processing_result", failing_save)
    document_id = upload(client, student)
    with caplog.at_level(logging.DEBUG):
        response = client.post(f"{API}/{document_id}/process", headers=student)
    assert response.status_code == 500 and response.json()["error"]["code"] == "DOCUMENT_PROCESSING_FAILED"
    assert_clean(caplog.text, caplog.records)
    assert "Processing failed" in caplog.text and "malformed JSON" in caplog.text


def test_generic_processing_failure_with_a_chained_error_is_logged_safely(client, student, monkeypatch, caplog):
    def failing_pdf(*args, **kwargs):
        raise chained_error()

    monkeypatch.setattr(pdf_processor, "process_pdf", failing_pdf)
    document_id = upload(client, student)
    with caplog.at_level(logging.DEBUG):
        response = client.post(f"{API}/{document_id}/process", headers=student)
    assert response.status_code == 500
    assert_clean(caplog.text, caplog.records)
    assert "caused by builtins.KeyError" in caplog.text


def test_unexpected_request_errors_never_reach_a_raw_traceback(client, student, monkeypatch, caplog):
    """
    Starlette's ServerErrorMiddleware re-raises after the handler, so the
    server would log the full traceback. SafeErrorMiddleware catches it
    first: the TestClient (which re-raises server exceptions) gets a 500.
    """
    document_id = upload(client, student)
    client.post(f"{API}/{document_id}/process", headers=student)

    def broken_search(*args, **kwargs):
        raise chained_error()

    monkeypatch.setattr(retrieval_service, "search", broken_search)
    with caplog.at_level(logging.DEBUG):
        response = client.post(f"{API}/{document_id}/search", headers=student, json={"q": "sampling"})
    assert response.status_code == 500 and response.json()["error"]["code"] == "INTERNAL_SERVER_ERROR"
    assert SECRET not in response.text
    assert_clean(caplog.text, caplog.records)
    assert f"Unhandled error during POST {API}/{document_id}/search" in caplog.text
    ours = [r.getMessage() for r in caplog.records if r.name.startswith("backend")]
    assert not any("sampling" in message for message in ours)              # never the query string
