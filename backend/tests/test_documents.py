
import json
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from backend.config import settings
from backend.database.connection import SessionLocal
from backend.models.user import User
from backend.modules.documents.models import ThesisDocument
from backend.modules.documents.processors import pdf_processor
from backend.tests.pdf_factory import (
    make_encrypted_pdf,
    make_pdf,
    make_valid_pdf,
)


def upload(client, headers, data, filename="thesis.pdf"):
    return client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": (filename, BytesIO(data), "application/pdf")}
    )


def stored_upload_files():
    return set(Path(settings.upload_directory).glob("*"))


def get_document_row(document_id):
    db = SessionLocal()
    try:
        return db.get(ThesisDocument, document_id)
    finally:
        db.close()


def create_authenticated_user(client):
    email = f"document_{uuid4().hex}@example.com"
    password = "securepassword123"

    registration = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password}
    )
    assert registration.status_code == 201

    login = client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password}
    )
    assert login.status_code == 200

    token = login.json()["access_token"]

    return email, {"Authorization": f"Bearer {token}"}


def cleanup_user(email):
    db = SessionLocal()

    try:
        user = db.query(User).filter(User.email == email).first()

        if user:
            documents = (
                db.query(ThesisDocument)
                .filter(ThesisDocument.user_id == user.id)
                .all()
            )

            for document in documents:
                Path(document.file_path).unlink(missing_ok=True)

            # ON DELETE CASCADE removes the user's documents and pages.
            db.delete(user)
            db.commit()
    finally:
        db.close()


def test_student_can_upload_pdf(client):
    email, headers = create_authenticated_user(client)

    try:
        response = upload(client, headers, make_valid_pdf())

        assert response.status_code == 201

        data = response.json()
        assert data["original_filename"] == "thesis.pdf"
        assert data["file_size"] > 0
        assert data["status"] == "uploaded"
        assert data["processing_status"] == "pending"

    finally:
        cleanup_user(email)


def test_invalid_pdfs_are_rejected_and_not_stored(client):
    """Fake, encrypted and empty files are rejected and leave no file behind."""
    email, headers = create_authenticated_user(client)

    cases = [
        (b"%PDF-1.4 fake test content", 400, "INVALID_PDF"),
        (make_encrypted_pdf(), 400, "INVALID_PDF"),
        (b"", 400, "EMPTY_FILE"),
    ]

    try:
        files_before = stored_upload_files()

        for data, expected_status, expected_code in cases:
            response = upload(client, headers, data)

            assert response.status_code == expected_status
            assert response.json()["error"]["code"] == expected_code

        assert stored_upload_files() == files_before

    finally:
        cleanup_user(email)


def test_oversized_upload_is_rejected(client, monkeypatch):
    email, headers = create_authenticated_user(client)
    monkeypatch.setattr(settings, "max_upload_size_mb", 0)

    try:
        files_before = stored_upload_files()

        response = upload(client, headers, make_valid_pdf())

        assert response.status_code == 413
        assert response.json()["error"]["code"] == "FILE_TOO_LARGE"
        assert stored_upload_files() == files_before

    finally:
        cleanup_user(email)


def test_non_pdf_upload_is_rejected(client):
    email, headers = create_authenticated_user(client)

    try:
        response = client.post(
            "/api/v1/documents/upload",
            headers=headers,
            files={
                "file": (
                    "notes.txt",
                    BytesIO(b"Some text"),
                    "text/plain"
                )
            }
        )

        assert response.status_code == 400

    finally:
        cleanup_user(email)


def test_student_can_list_documents(client):
    email, headers = create_authenticated_user(client)

    try:
        assert upload(client, headers, make_valid_pdf()).status_code == 201

        response = client.get(
            "/api/v1/documents/",
            headers=headers
        )

        assert response.status_code == 200
        assert len(response.json()) == 1

    finally:
        cleanup_user(email)


def test_document_endpoints_require_authentication(client):
    response = client.get("/api/v1/documents/")
    assert response.status_code == 401


def test_student_can_retrieve_own_document(client):
    email, headers = create_authenticated_user(client)

    try:
        upload_response = client.post(
            "/api/v1/documents/upload",
            headers=headers,
            files={
                "file": (
                    "thesis.pdf",
                    BytesIO(make_valid_pdf()),
                    "application/pdf"
                )
            }
        )

        assert upload_response.status_code == 201
        document_id = upload_response.json()["id"]

        response = client.get(
            f"/api/v1/documents/{document_id}",
            headers=headers
        )

        assert response.status_code == 200
        assert response.json()["id"] == document_id
        assert response.json()["original_filename"] == "thesis.pdf"

    finally:
        cleanup_user(email)


def test_student_cannot_retrieve_nonexistent_document(client):
    email, headers = create_authenticated_user(client)

    try:
        response = client.get(
            "/api/v1/documents/999999",
            headers=headers
        )

        assert response.status_code == 404
        assert response.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"

    finally:
        cleanup_user(email)


def test_student_can_delete_own_document(client):
    email, headers = create_authenticated_user(client)

    try:
        upload_response = client.post(
            "/api/v1/documents/upload",
            headers=headers,
            files={
                "file": (
                    "thesis.pdf",
                    BytesIO(make_valid_pdf()),
                    "application/pdf"
                )
            }
        )

        assert upload_response.status_code == 201
        document_id = upload_response.json()["id"]

        # Process for real so there are output files to clean up.
        process_response = client.post(
            f"/api/v1/documents/{document_id}/process",
            headers=headers
        )
        assert process_response.status_code == 200

        row = get_document_row(document_id)
        pdf_file = Path(row.file_path)
        output_dir = Path(row.processed_output_path)
        assert pdf_file.is_file()
        assert output_dir.is_dir()

        delete_response = client.delete(
            f"/api/v1/documents/{document_id}",
            headers=headers
        )

        assert delete_response.status_code == 204
        assert not pdf_file.exists()
        assert not output_dir.exists()

        retrieve_response = client.get(
            f"/api/v1/documents/{document_id}",
            headers=headers
        )

        assert retrieve_response.status_code == 404

    finally:
        cleanup_user(email)


def test_student_cannot_delete_another_students_document(client):
    owner_email, owner_headers = create_authenticated_user(client)
    other_email, other_headers = create_authenticated_user(client)

    try:
        upload_response = client.post(
            "/api/v1/documents/upload",
            headers=owner_headers,
            files={
                "file": (
                    "private_thesis.pdf",
                    BytesIO(make_valid_pdf()),
                    "application/pdf"
                )
            }
        )

        assert upload_response.status_code == 201
        document_id = upload_response.json()["id"]

        # Another student cannot see, read, process or delete it.
        for method, suffix in [
            ("get", ""),
            ("get", "/content"),
            ("post", "/process"),
            ("delete", ""),
        ]:
            response = getattr(client, method)(
                f"/api/v1/documents/{document_id}{suffix}",
                headers=other_headers
            )
            assert response.status_code == 404
            assert response.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"

        owner_retrieve_response = client.get(
            f"/api/v1/documents/{document_id}",
            headers=owner_headers
        )

        assert owner_retrieve_response.status_code == 200

    finally:
        cleanup_user(owner_email)
        cleanup_user(other_email)

def install_fake_pdf_processor(monkeypatch, should_fail=False):
    def fake_process_pdf(file_path, output_dir, render_dpi=150):
        if should_fail:
            raise RuntimeError("Simulated PDF processing failure.")

        output_dir.mkdir(parents=True, exist_ok=True)

        def page(number, text):
            return {
                "page_number": number, "page_label": None,
                "native_text": text, "ocr_text": "", "ocr_status": "not_needed",
                "ocr_error": None, "is_blank": False,
                "text_source": "native", "char_count": len(text),
            }

        return {
            "page_count": 2,
            "metadata": {"title": "Test Thesis"},
            "render_dpi": render_dpi,
            "ocr_available": False,
            "image_count": 0,
            "pages": [
                page(1, "Chapter 1: Introduction"),
                page(2, "This is extracted thesis text."),
            ],
            "visual_assets": [],
            "ocr_counts": {},
        }

    # Replace the real function for the duration of one test only.
    monkeypatch.setattr(pdf_processor, "process_pdf", fake_process_pdf)


def test_student_can_process_own_document(client, monkeypatch):
    email, headers = create_authenticated_user(client)

    try:
        upload_response = client.post(
            "/api/v1/documents/upload",
            headers=headers,
            files={
                "file": (
                    "thesis.pdf",
                    BytesIO(make_valid_pdf()),
                    "application/pdf"
                )
            }
        )

        assert upload_response.status_code == 201
        document_id = upload_response.json()["id"]

        install_fake_pdf_processor(monkeypatch)

        process_response = client.post(
            f"/api/v1/documents/{document_id}/process",
            headers=headers
        )

        assert process_response.status_code == 200

        processed_document = process_response.json()

        assert processed_document["processing_status"] == "completed"
        assert processed_document["page_count"] == 2
        assert processed_document["processed_at"] is not None

        content_response = client.get(
            f"/api/v1/documents/{document_id}/content",
            headers=headers
        )

        assert content_response.status_code == 200
        assert "Introduction" in content_response.json()["text"]

    finally:
        cleanup_user(email)


def test_failed_processing_marks_document_as_failed(client, monkeypatch):
    email, headers = create_authenticated_user(client)

    try:
        upload_response = client.post(
            "/api/v1/documents/upload",
            headers=headers,
            files={
                "file": (
                    "thesis.pdf",
                    BytesIO(make_valid_pdf()),
                    "application/pdf"
                )
            }
        )

        assert upload_response.status_code == 201
        document_id = upload_response.json()["id"]

        install_fake_pdf_processor(monkeypatch, should_fail=True)

        process_response = client.post(
            f"/api/v1/documents/{document_id}/process",
            headers=headers
        )

        assert process_response.status_code == 500

        document_response = client.get(
            f"/api/v1/documents/{document_id}",
            headers=headers
        )

        assert document_response.status_code == 200
        assert document_response.json()["processing_status"] == "failed"
        # The student sees a safe message, never the technical exception text.
        processing_error = document_response.json()["processing_error"]
        assert "could not be processed" in processing_error
        assert "Simulated" not in processing_error
        assert "Simulated" not in process_response.text

    finally:
        cleanup_user(email)


def test_content_requires_completed_processing(client):
    email, headers = create_authenticated_user(client)

    try:
        document_id = upload(client, headers, make_valid_pdf()).json()["id"]

        response = client.get(
            f"/api/v1/documents/{document_id}/content",
            headers=headers
        )

        assert response.status_code == 409
        assert response.json()["error"]["code"] == "DOCUMENT_NOT_PROCESSED"

    finally:
        cleanup_user(email)


def test_mixed_thesis_completes_when_ocr_is_unavailable(client, monkeypatch):
    """
    Real processing (no fake processor): a text page, a blank page and a
    scanned-looking page. Without OCR the document must still complete,
    keep the text page, and record what happened to every page.
    """
    monkeypatch.setattr(
        pdf_processor, "resolve_tesseract_cmd", lambda configured: None
    )
    email, headers = create_authenticated_user(client)

    pdf = make_pdf([
        {"text": "Chapter 1 Introduction: this thesis studies viva preparation."},
        {},
        {"image": True},
    ])

    try:
        document_id = upload(client, headers, pdf).json()["id"]

        response = client.post(
            f"/api/v1/documents/{document_id}/process",
            headers=headers
        )

        assert response.status_code == 200
        assert response.json()["processing_status"] == "completed"
        assert response.json()["page_count"] == 3

        content = client.get(
            f"/api/v1/documents/{document_id}/content",
            headers=headers
        ).json()
        assert "Chapter 1 Introduction" in content["text"]

        # Page status lives in the database, exposed through /pages.
        pages = client.get(
            f"/api/v1/documents/{document_id}/pages", headers=headers
        ).json()
        assert [page["ocr_status"] for page in pages] == [
            "not_needed", "skipped_blank", "unavailable"
        ]
        assert [page["text_source"] for page in pages] == ["native", "none", "none"]

        summary = response.json()["page_summary"]
        assert summary["blank_pages"] == 1
        assert summary["ocr_unavailable_pages"] == 1
        assert summary["pages_with_text"] == 1

        # The manifest holds diagnostics, not page text or page statuses.
        manifest = json.loads(
            (Path(get_document_row(document_id).processed_output_path) / "manifest.json")
            .read_text(encoding="utf-8")
        )
        assert manifest["ocr_available"] is False
        assert "pages" not in manifest
        assert [d["page_number"] for d in manifest["ocr_diagnostics"]] == [3]

    finally:
        cleanup_user(email)


def test_blank_pdf_fails_with_no_extractable_text(client):
    email, headers = create_authenticated_user(client)

    try:
        document_id = upload(client, headers, make_pdf([{}, {}])).json()["id"]

        response = client.post(
            f"/api/v1/documents/{document_id}/process",
            headers=headers
        )

        assert response.status_code == 422
        assert response.json()["error"]["code"] == "NO_EXTRACTABLE_TEXT"

        document = client.get(
            f"/api/v1/documents/{document_id}",
            headers=headers
        ).json()
        assert document["processing_status"] == "failed"
        assert "every page is blank" in document["processing_error"]

    finally:
        cleanup_user(email)
