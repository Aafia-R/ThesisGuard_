"""
Checkpoint 3.1: UTC timestamps, deletion during processing (including SQLite
id reuse), and safe cleanup of orphaned files.
"""

import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from backend.config import settings
from backend.database.connection import SessionLocal
from backend.modules.documents.models import DocumentPage, ThesisDocument
from backend.modules.documents.processors import pdf_processor
from backend.modules.documents.storage import (
    document_output_root,
    processed_dir,
    sweep_orphaned_files,
    uploads_dir,
)
from backend.tests.pdf_factory import make_pdf

PASSWORD = "securepassword123"


@pytest.fixture
def student(client):
    email = f"reliability_{uuid4().hex}@example.com"
    client.post("/api/v1/auth/register", json={"email": email, "password": PASSWORD})
    token = client.post(
        "/api/v1/auth/login", json={"email": email, "password": PASSWORD}
    ).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def upload(client, headers, text):
    pdf = make_pdf([{"text": text}])
    response = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": ("thesis.pdf", pdf, "application/pdf")},
    )
    assert response.status_code == 201
    return response.json()["id"]


def row(document_id):
    db = SessionLocal()
    try:
        return db.get(ThesisDocument, document_id)
    finally:
        db.close()


def page_texts(document_id):
    db = SessionLocal()
    try:
        return [p.native_text for p in db.query(DocumentPage).filter_by(document_id=document_id)]
    finally:
        db.close()


# --- UTC timestamps -------------------------------------------------------------


def test_api_timestamps_are_utc_with_z_suffix(client, student):
    document_id = upload(client, student, "Chapter 1 Introduction: a thesis about timestamps.")
    processed = client.post(f"/api/v1/documents/{document_id}/process", headers=student).json()

    for value in [processed["uploaded_at"], processed["processed_at"]]:
        assert value.endswith("Z")
        assert datetime.fromisoformat(value).utcoffset() == timedelta(0)

    listed = client.get("/api/v1/documents/", headers=student).json()
    assert listed[0]["uploaded_at"].endswith("Z")


def test_orm_reads_aware_utc_and_storage_format_is_unchanged(client, student):
    document_id = upload(client, student, "Chapter 1 Introduction: a thesis about timestamps.")

    # A non-UTC value is converted to UTC on write.
    plus_two = timezone(timedelta(hours=2))
    db = SessionLocal()
    try:
        document = db.get(ThesisDocument, document_id)
        document.processed_at = datetime(2026, 11, 22, 12, 0, 0, tzinfo=plus_two)
        db.commit()
        db.expire_all()
        assert db.get(ThesisDocument, document_id).processed_at == datetime(
            2026, 11, 22, 10, 0, 0, tzinfo=timezone.utc
        )
        assert db.get(ThesisDocument, document_id).processed_at.tzinfo == timezone.utc
    finally:
        db.close()

    # The stored text is the same plain format as before (no offset added),
    # so rows written before and after this change compare consistently.
    database_file = settings.database_url.removeprefix("sqlite:///")
    with sqlite3.connect(database_file) as connection:
        stored = connection.execute(
            "SELECT processed_at FROM thesis_documents WHERE id = ?", (document_id,)
        ).fetchone()[0]
    assert stored == "2026-11-22 10:00:00.000000"


# --- Deletion during processing ------------------------------------------------------


def test_deleted_run_never_affects_new_document_with_reused_id(client, student, monkeypatch):
    """
    1. Document A begins processing.
    2. A is deleted while processing continues.
    3. A new document B receives the same SQLite id.
    4. A's old run finishes. It must not touch B's files or rows.
    """
    a_id = upload(client, student, "Document A text: the original thesis being processed now.")
    a = row(a_id)
    a_root = document_output_root(a.user_id, a.id, a.stored_filename)
    a_upload = uploads_dir() / a.stored_filename

    real_process_pdf = pdf_processor.process_pdf
    seen = {}

    def a_is_deleted_midway(file_path, output_dir, render_dpi=150):
        if seen:  # B's own processing (step 3) runs normally
            return real_process_pdf(file_path, output_dir, render_dpi)

        result = real_process_pdf(file_path, output_dir, render_dpi)

        # Step 2: A is deleted while its run is still in progress.
        assert client.delete(f"/api/v1/documents/{a_id}", headers=student).status_code == 204

        # Step 3: B is uploaded, receives the reused id, and is processed.
        seen["b_id"] = upload(client, student, "Document B text: a completely different thesis here.")
        seen["b_process"] = client.post(f"/api/v1/documents/{seen['b_id']}/process", headers=student)

        # A's run keeps writing into its own folder after deletion.
        (output_dir / "pages" / "late_write.png").write_bytes(b"late")
        return result

    monkeypatch.setattr(pdf_processor, "process_pdf", a_is_deleted_midway)

    # Step 4: A's run finishes.
    a_response = client.post(f"/api/v1/documents/{a_id}/process", headers=student)

    b_id = seen["b_id"]
    assert b_id == a_id, "precondition: SQLite reused the id"
    assert seen["b_process"].status_code == 200

    # A's run reports the deletion and leaves nothing behind.
    assert a_response.status_code == 404
    assert a_response.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"
    assert not a_root.exists()
    assert not a_upload.exists()

    # B is completely intact: row, pages, upload and output folder.
    b = row(b_id)
    b_root = document_output_root(b.user_id, b.id, b.stored_filename)
    assert b.stored_filename != a.stored_filename
    assert b.processing_status == "completed"
    assert page_texts(b_id) == ["Document B text: a completely different thesis here."]
    assert (uploads_dir() / b.stored_filename).is_file()
    assert b_root != a_root
    assert [p.name for p in b_root.iterdir()] == [Path(b.processed_output_path).name]
    assert (Path(b.processed_output_path) / "manifest.json").is_file()


def test_document_folder_name_includes_upload_uuid(client, student):
    document_id = upload(client, student, "Chapter 1 Introduction: folder naming test text.")
    client.post(f"/api/v1/documents/{document_id}/process", headers=student)
    document = row(document_id)

    folder = Path(document.processed_output_path).parent
    assert folder.name == f"{document_id}-{Path(document.stored_filename).stem}"


# --- Orphan sweep ---------------------------------------------------------------------


def make_old(path: Path):
    old = time.time() - 3 * 3600
    for current, dirs, files in os.walk(path) if path.is_dir() else [(str(path.parent), [], [path.name])]:
        for name in dirs + files:
            os.utime(os.path.join(current, name), (old, old))
    os.utime(path, (old, old))


def test_orphan_sweep_removes_only_old_unreferenced_files(client, student):
    live_id = upload(client, student, "Chapter 1 Introduction: a live document that must stay.")
    client.post(f"/api/v1/documents/{live_id}/process", headers=student)
    live = row(live_id)
    live_root = document_output_root(live.user_id, live.id, live.stored_filename)
    make_old(live_root)
    make_old(uploads_dir() / live.stored_filename)

    user_dir = processed_dir() / str(live.user_id)
    old_orphan_folder = user_dir / f"999-{uuid4().hex}"
    legacy_orphan_folder = user_dir / "998"
    fresh_orphan_folder = user_dir / f"997-{uuid4().hex}"
    unrelated_folder = user_dir / "my-notes"
    old_orphan_upload = uploads_dir() / f"{uuid4().hex}.pdf"
    fresh_orphan_upload = uploads_dir() / f"{uuid4().hex}.pdf"
    unrelated_file = uploads_dir() / "readme.txt"

    for folder in [old_orphan_folder, legacy_orphan_folder, fresh_orphan_folder, unrelated_folder]:
        (folder / "gen").mkdir(parents=True)
        (folder / "gen" / "manifest.json").write_text("{}")
    for file in [old_orphan_upload, fresh_orphan_upload, unrelated_file]:
        file.write_bytes(b"%PDF")
    for path in [old_orphan_folder, legacy_orphan_folder, unrelated_folder, old_orphan_upload, unrelated_file]:
        make_old(path)

    db = SessionLocal()
    try:
        removed = sweep_orphaned_files(db)
    finally:
        db.close()

    assert removed == {"uploads": 1, "processing_folders": 2}
    assert not old_orphan_folder.exists()
    assert not legacy_orphan_folder.exists()
    assert not old_orphan_upload.exists()
    # Kept: live documents, anything recent, anything ThesisGuard didn't create.
    assert live_root.exists() and (uploads_dir() / live.stored_filename).exists()
    assert fresh_orphan_folder.exists() and fresh_orphan_upload.exists()
    assert unrelated_folder.exists() and unrelated_file.exists()


def test_orphan_sweep_is_recent_if_anything_inside_changed(client, student):
    """A folder whose top level looks old but whose contents are still being written is kept."""
    user_dir = processed_dir() / "424242"
    folder = user_dir / f"1-{uuid4().hex}"
    (folder / "gen").mkdir(parents=True)
    make_old(folder)
    (folder / "gen" / "page_0001.png").write_bytes(b"being written now")
    os.utime(folder, (time.time() - 3 * 3600,) * 2)

    db = SessionLocal()
    try:
        sweep_orphaned_files(db)
    finally:
        db.close()

    assert folder.exists()


def test_delete_succeeds_while_pdf_is_locked_and_run_removes_it(client, student, monkeypatch):
    """
    Found on a live server: on Windows the PDF cannot be deleted while the
    processing run has it open. The delete must still succeed (204), and the
    run must remove the PDF once it notices the deletion.
    """
    document_id = upload(client, student, "Chapter 1 Introduction: a document deleted mid-run.")
    document = row(document_id)
    pdf_path = uploads_dir() / document.stored_filename
    real_process_pdf = pdf_processor.process_pdf
    real_unlink = Path.unlink
    state = {"open": False}

    def unlink_like_windows(self, missing_ok=False):
        if state["open"] and self.name == document.stored_filename:
            raise PermissionError("[WinError 32] The file is being used by another process")
        return real_unlink(self, missing_ok=missing_ok)

    def delete_while_open(file_path, output_dir, render_dpi=150):
        state["open"] = True          # PyMuPDF has the PDF open
        result = real_process_pdf(file_path, output_dir, render_dpi)
        state["delete"] = client.delete(f"/api/v1/documents/{document_id}", headers=student)
        state["exists_after_delete"] = pdf_path.exists()
        state["open"] = False         # processing finished reading the PDF
        return result

    monkeypatch.setattr(Path, "unlink", unlink_like_windows)
    monkeypatch.setattr(pdf_processor, "process_pdf", delete_while_open)

    response = client.post(f"/api/v1/documents/{document_id}/process", headers=student)

    assert state["delete"].status_code == 204       # no misleading 500
    assert state["exists_after_delete"] is True     # really was locked
    assert response.status_code == 404
    assert not pdf_path.exists()                    # the run removed it
