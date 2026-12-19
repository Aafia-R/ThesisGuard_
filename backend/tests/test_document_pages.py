"""
Page-level storage: the database owns page text and status, every
processing run is one consistent "generation", failed reprocessing keeps
the previous result, and leases protect against overlapping runs.
"""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy.exc import IntegrityError

from backend.database.connection import SessionLocal, engine
from backend.models.user import User
from backend.modules.documents.models import DocumentPage, ThesisDocument
from backend.modules.documents.processing_service import recover_interrupted_processing
from backend.modules.documents.processors import ocr_processor, pdf_processor
from backend.modules.documents.storage import document_output_root
from backend.tests.pdf_factory import make_pdf, make_valid_pdf

LONG = "1.1 Background: this thesis examines viva preparation in detail."

# Physical pages 1-4 print as i, ii, 1, 2 (roman front matter, then arabic).
MIXED_PDF = make_pdf(
    [
        {"text": LONG},              # 1: sufficient native text
        {},                          # 2: genuinely blank
        {"image": True},             # 3: scanned page
        {"text": "Chapter 3"},       # 4: short title page
    ],
    page_labels=[
        {"startpage": 0, "prefix": "", "style": "r", "firstpagenum": 1},
        {"startpage": 2, "prefix": "", "style": "D", "firstpagenum": 1},
    ],
)

FAKE_OCR = {
    "page_0003.png": "Scanned methodology section text.",
    "page_0004.png": "Chapter 3",
}


@pytest.fixture
def fake_ocr(monkeypatch):
    monkeypatch.setattr(pdf_processor, "resolve_tesseract_cmd", lambda configured: "tesseract")
    monkeypatch.setattr(
        ocr_processor,
        "extract_text_from_image",
        lambda path, tesseract_cmd, language="eng": FAKE_OCR.get(path.name, ""),
    )


@pytest.fixture
def student(client):
    email = f"pages_{uuid4().hex}@example.com"
    client.post("/api/v1/auth/register", json={"email": email, "password": "securepassword123"})
    token = client.post(
        "/api/v1/auth/login", json={"email": email, "password": "securepassword123"}
    ).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def upload(client, headers, data=MIXED_PDF):
    response = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": ("thesis.pdf", data, "application/pdf")},
    )
    assert response.status_code == 201
    return response.json()["id"]


def process(client, headers, document_id):
    return client.post(f"/api/v1/documents/{document_id}/process", headers=headers)


def document_row(document_id):
    db = SessionLocal()
    try:
        return db.get(ThesisDocument, document_id)
    finally:
        db.close()


def set_lease(document_id, started_at):
    # Through the ORM, so the datetime is stored exactly as the app stores it.
    db = SessionLocal()
    try:
        row = db.get(ThesisDocument, document_id)
        row.processing_status = "processing"
        row.processing_started_at = started_at
        db.commit()
    finally:
        db.close()


def generation_folders(document_id):
    row = document_row(document_id)
    root = document_output_root(row.user_id, document_id, row.stored_filename)
    return sorted(p.name for p in root.iterdir()) if root.exists() else []


# --- Storage -----------------------------------------------------------------


def test_processing_stores_canonical_pages(client, student, fake_ocr):
    document_id = upload(client, student)

    response = process(client, student, document_id)
    assert response.status_code == 200

    pages = client.get(f"/api/v1/documents/{document_id}/pages", headers=student).json()

    assert [(p["page_number"], p["page_label"], p["text_source"], p["ocr_status"]) for p in pages] == [
        (1, "i", "native", "not_needed"),
        (2, "ii", "none", "skipped_blank"),
        (3, "1", "ocr", "completed"),
        (4, "2", "ocr", "completed"),
    ]
    assert "text" not in pages[0]  # the list stays small

    title_page = client.get(f"/api/v1/documents/{document_id}/pages/4", headers=student).json()
    # Native and OCR both kept, but the canonical text is NOT duplicated.
    assert title_page["native_text"] == "Chapter 3"
    assert title_page["ocr_text"] == "Chapter 3"
    assert title_page["text"] == "Chapter 3"

    content = client.get(f"/api/v1/documents/{document_id}/content", headers=student).json()
    assert "Chapter 3\n\nChapter 3" not in content["text"]
    assert "--- Page 3 ---\nScanned methodology section text." in content["text"]

    assert response.json()["page_summary"] == {
        "total_pages": 4, "pages_with_text": 3, "native_pages": 1, "ocr_pages": 2,
        "native_and_ocr_pages": 0, "blank_pages": 1, "ocr_unavailable_pages": 0,
        "ocr_failed_pages": 0, "ocr_timeout_pages": 0,
    }


def test_manifest_belongs_to_its_generation(client, student, fake_ocr):
    document_id = upload(client, student)
    process(client, student, document_id)

    output = Path(document_row(document_id).processed_output_path)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["generation_id"] == output.name
    # No competing copies of page text or page status.
    assert "pages" not in manifest
    assert LONG not in json.dumps(manifest)
    # Every asset path is relative and points at a real file in THIS folder.
    for asset in manifest["visual_assets"]:
        assert not Path(asset["path"]).is_absolute()
        assert (output / asset["path"]).is_file()


# --- Reprocessing -------------------------------------------------------------


def test_reprocessing_replaces_pages_and_old_generation(client, student, fake_ocr):
    document_id = upload(client, student)
    process(client, student, document_id)
    first_output = document_row(document_id).processed_output_path

    assert process(client, student, document_id).status_code == 200

    second_output = document_row(document_id).processed_output_path
    db = SessionLocal()
    try:
        page_rows = db.query(DocumentPage).filter_by(document_id=document_id).count()
    finally:
        db.close()

    assert second_output != first_output
    assert page_rows == 4  # replaced, not duplicated
    assert generation_folders(document_id) == [Path(second_output).name]


def test_failed_reprocessing_keeps_previous_result(client, student, fake_ocr, monkeypatch):
    document_id = upload(client, student)
    process(client, student, document_id)
    before = document_row(document_id)
    content_before = client.get(f"/api/v1/documents/{document_id}/content", headers=student).json()

    def failing_process_pdf(file_path, output_dir, render_dpi=150):
        output_dir.mkdir(parents=True)
        (output_dir / "partial.png").write_bytes(b"half-written")
        raise RuntimeError("simulated crash in the middle of processing")

    monkeypatch.setattr(pdf_processor, "process_pdf", failing_process_pdf)

    response = process(client, student, document_id)
    assert response.status_code == 500

    after = client.get(f"/api/v1/documents/{document_id}", headers=student).json()
    assert after["processing_status"] == "failed"
    assert "could not be processed" in after["processing_error"]
    # The previous successful result is untouched.
    assert after["page_summary"]["total_pages"] == 4
    assert document_row(document_id).processed_output_path == before.processed_output_path
    assert document_row(document_id).processed_at == before.processed_at
    assert client.get(f"/api/v1/documents/{document_id}/content", headers=student).json() == content_before
    # The half-written generation was discarded.
    assert generation_folders(document_id) == [Path(before.processed_output_path).name]


def test_abandoned_folders_are_swept_on_next_run(client, student, fake_ocr):
    document_id = upload(client, student)
    process(client, student, document_id)

    row = document_row(document_id)
    root = document_output_root(row.user_id, document_id, row.stored_filename)
    (root / "abandoned-generation").mkdir()                 # crashed run
    (root / "extracted_text.txt").write_text("legacy")      # old layout

    process(client, student, document_id)

    assert generation_folders(document_id) == [Path(document_row(document_id).processed_output_path).name]


# --- Lease ----------------------------------------------------------------------


def test_fresh_lease_blocks_and_stale_lease_is_taken_over(client, student, fake_ocr):
    document_id = upload(client, student)

    set_lease(document_id, datetime.now(timezone.utc))
    blocked = process(client, student, document_id)
    assert blocked.status_code == 409
    assert blocked.json()["error"]["code"] == "DOCUMENT_ALREADY_PROCESSING"

    set_lease(document_id, datetime.now(timezone.utc) - timedelta(hours=2))
    assert process(client, student, document_id).status_code == 200


def test_superseded_run_does_not_save(client, student, fake_ocr, monkeypatch):
    document_id = upload(client, student)
    newer_lease = datetime.now(timezone.utc) + timedelta(seconds=5)
    real_process_pdf = pdf_processor.process_pdf

    def taken_over_midway(file_path, output_dir, render_dpi=150):
        result = real_process_pdf(file_path, output_dir, render_dpi)
        set_lease(document_id, newer_lease)  # another run claimed the document
        return result

    monkeypatch.setattr(pdf_processor, "process_pdf", taken_over_midway)

    response = process(client, student, document_id)

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "DOCUMENT_PROCESSING_SUPERSEDED"
    row = document_row(document_id)
    assert row.processing_status == "processing"  # still the newer run's
    assert row.processed_output_path is None
    assert generation_folders(document_id) == []
    assert client.get(f"/api/v1/documents/{document_id}", headers=student).json()["page_summary"] is None


def test_startup_recovery_only_fails_stale_runs(client, student):
    stale_id = upload(client, student, make_valid_pdf())
    active_id = upload(client, student, make_valid_pdf())
    set_lease(stale_id, datetime.now(timezone.utc) - timedelta(hours=2))
    set_lease(active_id, datetime.now(timezone.utc))

    db = SessionLocal()
    try:
        recover_interrupted_processing(db)
    finally:
        db.close()

    assert document_row(stale_id).processing_status == "failed"
    assert "interrupted" in document_row(stale_id).processing_error
    assert document_row(active_id).processing_status == "processing"


# --- API and ownership ---------------------------------------------------------


def test_page_endpoints_errors_and_ownership(client, student, fake_ocr):
    document_id = upload(client, student)

    not_yet = client.get(f"/api/v1/documents/{document_id}/pages", headers=student)
    assert not_yet.status_code == 409
    assert not_yet.json()["error"]["code"] == "DOCUMENT_NOT_PROCESSED"

    process(client, student, document_id)

    missing = client.get(f"/api/v1/documents/{document_id}/pages/99", headers=student)
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "PAGE_NOT_FOUND"
    assert client.get(f"/api/v1/documents/{document_id}/pages/0", headers=student).status_code == 422

    other_email = f"other_{uuid4().hex}@example.com"
    client.post("/api/v1/auth/register", json={"email": other_email, "password": "securepassword123"})
    other = {"Authorization": "Bearer " + client.post(
        "/api/v1/auth/login", json={"email": other_email, "password": "securepassword123"}
    ).json()["access_token"]}

    for path in ["/pages", "/pages/1"]:
        response = client.get(f"/api/v1/documents/{document_id}{path}", headers=other)
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"


# --- Database integrity -------------------------------------------------------------


def test_foreign_keys_are_enforced_and_cascade(client, student, fake_ocr):
    with engine.connect() as connection:
        assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1

    document_id = upload(client, student)
    process(client, student, document_id)
    row = document_row(document_id)
    user_id = row.user_id
    root = document_output_root(user_id, document_id, row.stored_filename)

    db = SessionLocal()
    try:
        # Duplicate page numbers are rejected by the unique constraint.
        db.add(DocumentPage(document_id=document_id, page_number=1, text_source="none",
                            ocr_status="not_needed", is_blank=True, char_count=0))
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        # Deleting the user removes their documents and pages.
        db.delete(db.get(User, user_id))
        db.commit()

        assert db.query(ThesisDocument).filter_by(id=document_id).count() == 0
        assert db.query(DocumentPage).filter_by(document_id=document_id).count() == 0
    finally:
        db.close()

    assert root.exists()  # database cascade does not touch files...


def test_deleting_document_removes_pages_and_all_generations(client, student, fake_ocr):
    document_id = upload(client, student)
    process(client, student, document_id)
    row = document_row(document_id)
    root = document_output_root(row.user_id, document_id, row.stored_filename)

    assert client.delete(f"/api/v1/documents/{document_id}", headers=student).status_code == 204

    db = SessionLocal()
    try:
        assert db.query(DocumentPage).filter_by(document_id=document_id).count() == 0
    finally:
        db.close()
    assert not root.exists()  # ...but the delete endpoint does
