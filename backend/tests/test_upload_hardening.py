"""
Security hardening of the upload and processing path (2026-12-04).

Every uploaded PDF is treated as hostile. These tests check that bad files are
refused cleanly, that limits stop oversized or "bomb" PDFs, that file names can
never choose where a file is stored, and the HTTP-level safeguards (body size
limit, security headers, sign-in throttle).
"""

import asyncio
import json
from pathlib import Path

import pymupdf
import pytest

from backend.config import settings
from backend.modules.documents.errors import PdfLimitError
from backend.modules.documents.processors import pdf_processor
from backend.modules.documents.service import clean_display_filename
from backend.shared import login_throttle
from backend.shared.http_hardening import BodySizeLimitMiddleware, max_request_bytes
from backend.tests.pdf_factory import make_encrypted_pdf, make_pdf, make_valid_pdf
from backend.tests.test_documents import (
    cleanup_user,
    create_authenticated_user,
    get_document_row,
    stored_upload_files,
    upload,
)

TEXT = "Chapter 1 Introduction: this thesis studies viva preparation."
PNG = bytes.fromhex("89504e470d0a1a0a0000000d49484452") + b"\x00" * 64


# --- Upload: what is refused -------------------------------------------------------------------


@pytest.mark.parametrize("data", [
    PNG,                                        # an image renamed to .pdf
    b"MZ\x90\x00" + b"\x00" * 200,              # a Windows program renamed to .pdf
    b"<html><script>alert(1)</script></html>",  # HTML renamed to .pdf
    b"%PDF-1.7\n" + b"\x00garbage" * 50,         # a PDF header with nothing valid behind it
    make_valid_pdf()[:120],                     # a truncated PDF
    make_encrypted_pdf(),                       # password-protected
])
def test_files_that_are_not_readable_pdfs_are_refused_and_not_kept(client, data):
    email, headers = create_authenticated_user(client)
    try:
        before = stored_upload_files()
        response = upload(client, headers, data)
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "INVALID_PDF"
        assert stored_upload_files() == before
    finally:
        cleanup_user(email)


def test_a_pdf_header_is_required_even_if_pymupdf_could_read_the_file(client, monkeypatch):
    email, headers = create_authenticated_user(client)
    try:
        # Real PDF bytes, but with the "%PDF-" marker pushed past the first 1024 bytes.
        data = b" " * 2000 + make_valid_pdf()
        response = upload(client, headers, data)
        assert response.status_code == 400 and response.json()["error"]["code"] == "INVALID_PDF"
    finally:
        cleanup_user(email)


def test_too_many_pages_are_refused_at_upload(client, monkeypatch):
    email, headers = create_authenticated_user(client)
    monkeypatch.setattr(settings, "max_pdf_pages", 2)
    try:
        before = stored_upload_files()
        response = upload(client, headers, make_pdf([{"text": TEXT}] * 3))
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "PDF_TOO_MANY_PAGES"
        assert "2" in response.json()["error"]["message"]
        assert stored_upload_files() == before
    finally:
        cleanup_user(email)


# --- Upload: file names never choose the storage path -----------------------------------------


@pytest.mark.parametrize("name, shown", [
    ("../../../../Windows/evil.pdf", "evil.pdf"),
    ("..\\..\\config\\ai.pdf", "ai.pdf"),
    ("C:\\Users\\someone\\thesis.pdf", "thesis.pdf"),
])
def test_path_tricks_in_the_file_name_are_harmless(client, name, shown):
    email, headers = create_authenticated_user(client)
    try:
        response = upload(client, headers, make_valid_pdf(), filename=name)
        assert response.status_code == 201, response.text
        row = get_document_row(response.json()["id"])
        assert row.original_filename == shown
        # The file on disk has a random server-made name inside the upload folder.
        stored = Path(row.file_path).resolve()
        assert stored.parent == Path(settings.upload_directory).resolve()
        assert stored.name == row.stored_filename and len(stored.stem) == 32 and stored.suffix == ".pdf"
    finally:
        cleanup_user(email)


def test_display_names_are_capped_and_never_empty():
    assert len(clean_display_filename("a" * 400 + ".pdf")) <= 255
    assert clean_display_filename("a" * 400 + ".pdf").endswith(".pdf")
    assert clean_display_filename("../") == "thesis.pdf"
    # Control characters (null bytes, line breaks) are dropped.
    assert clean_display_filename("my" + chr(0) + "thesis" + chr(13) + chr(10) + ".pdf") == "mythesis.pdf"


# --- Request size: refused before the body is read ---------------------------------------------


def test_a_body_larger_than_any_upload_is_refused_up_front(client):
    email, headers = create_authenticated_user(client)
    try:
        before = stored_upload_files()
        response = client.post(
            "/api/v1/documents/upload",
            headers={**headers, "Content-Length": str(max_request_bytes() + 1),
                     "Content-Type": "multipart/form-data; boundary=x"},
            content=b"--x--",
        )
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "REQUEST_TOO_LARGE"
        assert stored_upload_files() == before
    finally:
        cleanup_user(email)


def test_a_body_without_honest_length_is_cut_off_while_streaming(monkeypatch):
    """A client can leave out Content-Length; the middleware counts bytes as they arrive."""
    monkeypatch.setattr(settings, "max_upload_size_mb", 1)
    monkeypatch.setattr(settings, "voice_max_upload_mb", 1)
    limit = max_request_bytes()
    chunks = [b"x" * (512 * 1024)] * ((limit // (512 * 1024)) + 3)
    reads = {"n": 0}

    async def app(scope, receive, send):
        while True:                      # an app that keeps reading the body
            message = await receive()
            reads["n"] += 1
            if not message.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    async def receive():
        chunk = chunks.pop(0)
        return {"type": "http.request", "body": chunk, "more_body": bool(chunks)}

    sent = []

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/api/v1/documents/upload", "headers": []}
    asyncio.run(BodySizeLimitMiddleware(app)(scope, receive, send))

    assert sent[0]["status"] == 413
    assert json.loads(sent[1]["body"])["error"]["code"] == "REQUEST_TOO_LARGE"
    assert chunks, "the rest of the body was never read"


def test_normal_uploads_still_fit_under_the_limit():
    assert max_request_bytes() > settings.max_upload_size_mb * 1024 * 1024


# --- Processing: limits for hostile PDFs ----------------------------------------------------------


@pytest.fixture
def no_tesseract(monkeypatch):
    monkeypatch.setattr(pdf_processor, "resolve_tesseract_cmd", lambda configured: None)


def write(tmp_path, data: bytes) -> Path:
    path = tmp_path / "thesis.pdf"
    path.write_bytes(data)
    return path


def test_processing_also_enforces_the_page_limit(tmp_path, no_tesseract, monkeypatch):
    monkeypatch.setattr(settings, "max_pdf_pages", 1)
    with pytest.raises(PdfLimitError, match="too many pages"):
        pdf_processor.process_pdf(write(tmp_path, make_pdf([{"text": TEXT}] * 2)), tmp_path / "out")


def test_processing_stops_when_it_takes_too_long(tmp_path, no_tesseract, monkeypatch):
    monkeypatch.setattr(settings, "pdf_processing_max_seconds", -1)
    with pytest.raises(PdfLimitError, match="took too long"):
        pdf_processor.process_pdf(write(tmp_path, make_pdf([{"text": TEXT}])), tmp_path / "out")


def test_a_giant_page_is_rendered_at_a_capped_size(tmp_path, no_tesseract):
    document = pymupdf.open()
    page = document.new_page(width=14400, height=14400)       # 200 x 200 inches
    page.insert_text((72, 72), TEXT)
    data = document.tobytes()
    document.close()

    result = pdf_processor.process_pdf(write(tmp_path, data), tmp_path / "out")
    render = next(a for a in result["visual_assets"] if a["asset_type"] == "full_page_render")
    assert render["width"] * render["height"] <= settings.pdf_max_render_pixels


def test_safe_render_dpi_keeps_normal_pages_unchanged():
    a4 = pymupdf.Rect(0, 0, 595, 842)
    assert pdf_processor.safe_render_dpi(a4, 150, 25_000_000) == 150
    huge = pymupdf.Rect(0, 0, 14400, 14400)
    dpi = pdf_processor.safe_render_dpi(huge, 150, 25_000_000)
    assert dpi < 150 and (200 * dpi) ** 2 <= 25_000_000


def test_oversized_or_too_many_embedded_images_are_skipped(tmp_path, no_tesseract, monkeypatch):
    pdf = write(tmp_path, make_pdf([{"text": TEXT, "image": True}]))

    monkeypatch.setattr(settings, "pdf_max_image_pixels", 100)       # the 40 x 30 image is "too big"
    assert pdf_processor.process_pdf(pdf, tmp_path / "a")["image_count"] == 0

    monkeypatch.setattr(settings, "pdf_max_image_pixels", 40_000_000)
    monkeypatch.setattr(settings, "pdf_max_images", 0)
    assert pdf_processor.process_pdf(pdf, tmp_path / "b")["image_count"] == 0


def test_embedded_files_and_javascript_are_never_extracted(tmp_path, no_tesseract):
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), TEXT)
    document.embfile_add("payload.exe", b"MZ not really a program")
    document.set_metadata({"title": "x"})
    xref = document.pdf_catalog()
    document.xref_set_key(xref, "OpenAction", "<</S/JavaScript/JS(app.alert\\(1\\))>>")
    data = document.tobytes()
    document.close()

    out = tmp_path / "out"
    result = pdf_processor.process_pdf(write(tmp_path, data), out)
    assert result["page_count"] == 1
    written = {p.name for p in out.rglob("*") if p.is_file()}
    assert "payload.exe" not in written
    assert all(name.endswith(".png") for name in written)


def test_a_failed_processing_limit_is_shown_to_the_student(client, monkeypatch):
    from backend.tests.test_documents import install_fake_pdf_processor  # noqa: F401  (same helpers)

    email, headers = create_authenticated_user(client)
    try:
        document_id = upload(client, headers, make_valid_pdf()).json()["id"]
        monkeypatch.setattr(settings, "max_pdf_pages", 1)
        monkeypatch.setattr(pdf_processor, "resolve_tesseract_cmd", lambda configured: None)
        response = client.post(f"/api/v1/documents/{document_id}/process", headers=headers)
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "PDF_LIMIT_EXCEEDED"
        assert get_document_row(document_id).processing_status == "failed"
    finally:
        cleanup_user(email)


# --- HTTP basics ---------------------------------------------------------------------------------


def test_security_headers_are_on_every_api_response(client):
    response = client.get("/api/v1/health")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert "default-src 'none'" in response.headers["content-security-policy"]
    # Errors too.
    assert client.get("/api/v1/documents/").headers["x-frame-options"] == "DENY"
    # The interactive docs keep working (they load scripts from a CDN).
    assert "content-security-policy" not in client.get("/docs").headers


def test_jwt_secret_must_be_long():
    from pydantic import ValidationError

    from backend.config import Settings

    with pytest.raises(ValidationError):
        Settings(_env_file=None, jwt_secret_key="short")


@pytest.fixture
def strict_throttle(monkeypatch):
    login_throttle.reset()
    monkeypatch.setattr(settings, "login_max_failures", 3)
    yield
    login_throttle.reset()


def test_repeated_wrong_passwords_are_throttled(client, strict_throttle):
    email, _ = create_authenticated_user(client)
    try:
        for _ in range(3):
            wrong = client.post("/api/v1/auth/login", json={"email": email, "password": "wrong-password-1"})
            assert wrong.status_code == 401
        blocked = client.post("/api/v1/auth/login", json={"email": email, "password": "securepassword123"})
        assert blocked.status_code == 429
        assert blocked.json()["error"]["code"] == "TOO_MANY_LOGIN_ATTEMPTS"
        assert int(blocked.headers["retry-after"]) > 0
    finally:
        cleanup_user(email)


def test_the_throttle_window_expires_and_success_clears_it(strict_throttle):
    for t in range(3):
        login_throttle.record_failure("a@example.com", None, now=float(t))
    with pytest.raises(Exception):
        login_throttle.check_allowed("a@example.com", None, now=10.0)
    login_throttle.check_allowed("a@example.com", None, now=10.0 + settings.login_failure_window_seconds)
    login_throttle.record_success("a@example.com")
    login_throttle.check_allowed("a@example.com", None, now=11.0)
