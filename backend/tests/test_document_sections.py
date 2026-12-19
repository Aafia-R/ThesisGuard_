"""
Sections through the API and the database: storage with pages, re-detection,
failure isolation, ownership, and database-enforced integrity rules.
"""

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from sqlalchemy.exc import IntegrityError

from backend.database.connection import SessionLocal
from backend.modules.documents import processing_service, structure_service
from backend.modules.documents.models import DocumentSection, ThesisDocument
from backend.modules.documents.processors import pdf_processor
from backend.modules.documents.structure import STRUCTURE_ALGORITHM_VERSION
from backend.tests.pdf_factory import make_structured_pdf

P = ("p", "Body text explains the research context in plain thesis prose here.")
THESIS = make_structured_pdf(
    [
        [("h", "1 Introduction", 18), P, ("h", "1.1 Aims", 14), P],
        [("h", "2 Method", 18), P, ("h", "2.1 Design", 14), P],
    ],
    toc=[[1, "1 Introduction", 1], [2, "1.1 Aims", 1], [1, "2 Method", 2], [2, "2.1 Design", 2]],
)


@pytest.fixture(autouse=True)
def no_ocr(monkeypatch):
    monkeypatch.setattr(pdf_processor, "resolve_tesseract_cmd", lambda configured: None)


def make_student(client):
    email = f"sections_{uuid4().hex}@example.com"
    client.post("/api/v1/auth/register", json={"email": email, "password": "securepassword123"})
    token = client.post(
        "/api/v1/auth/login", json={"email": email, "password": "securepassword123"}
    ).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def student(client):
    return make_student(client)


def processed_document(client, headers, pdf=THESIS):
    document_id = client.post(
        "/api/v1/documents/upload", headers=headers,
        files={"file": ("thesis.pdf", pdf, "application/pdf")},
    ).json()["id"]
    response = client.post(f"/api/v1/documents/{document_id}/process", headers=headers)
    assert response.status_code == 200
    return document_id, response.json()


def sections_of(client, headers, document_id):
    return client.get(f"/api/v1/documents/{document_id}/sections", headers=headers).json()


def update_row(document_id, **values):
    db = SessionLocal()
    try:
        row = db.get(ThesisDocument, document_id)
        for key, value in values.items():
            setattr(row, key, value)
        db.commit()
    finally:
        db.close()


# --- Storage and API ----------------------------------------------------------------


def test_processing_stores_sections_with_pages(client, student):
    document_id, detail = processed_document(client, student)
    sections = sections_of(client, student, document_id)

    assert [(s["numbering"], s["title"], s["level"]) for s in sections] == [
        ("1", "Introduction", 1), ("1.1", "Aims", 2), ("2", "Method", 1), ("2.1", "Design", 2),
    ]
    assert sections[1]["parent_id"] == sections[0]["id"]
    assert all(s["detection_source"] == "combined" and s["heading_text_source"] == "native" for s in sections)
    assert all(not s["is_uncertain"] and s["review_status"] == "unreviewed" for s in sections)

    summary = detail["structure_summary"]
    assert summary["section_count"] == 4 and summary["top_level_count"] == 2 and summary["max_depth"] == 2
    assert summary["structure_version"] == STRUCTURE_ALGORITHM_VERSION
    assert summary["structure_outdated"] is False

    one = client.get(f"/api/v1/documents/{document_id}/sections/{sections[0]['id']}", headers=student).json()
    assert one["child_ids"] == [sections[1]["id"]]
    assert "bookmark_match" in one["evidence"]

    # Introduction ends at the end of page 1 (Method starts at offset 0 of
    # page 2), so page 2 touches only Method and its subsection.
    page = client.get(f"/api/v1/documents/{document_id}/pages/2", headers=student).json()
    assert [s["title"] for s in page["sections"]] == ["Method", "Design"]

    # Offsets point at the heading inside the canonical page text.
    method = sections[2]
    page_text = client.get(f"/api/v1/documents/{document_id}/pages/{method['start_page']}", headers=student).json()["text"]
    assert page_text[method["start_offset"]:].startswith("2 Method")


def test_section_owning_text_can_be_found_for_evidence(client, student):
    document_id, _ = processed_document(client, student)
    page_text = client.get(f"/api/v1/documents/{document_id}/pages/1", headers=student).json()["text"]

    db = SessionLocal()
    try:
        owner = structure_service.owning_section(db, document_id, 1, page_text.index("1.1 Aims") + 5)
        assert owner.title == "Aims"
        assert structure_service.text_of_section(db, owner).startswith("1.1 Aims")
    finally:
        db.close()


def test_reprocessing_replaces_sections(client, student):
    """
    Note: SQLite may hand out the SAME ids again after the old rows are
    deleted, so ids cannot show replacement (and must never be used as
    stable references). A marker on the old rows shows it instead.
    """
    document_id, _ = processed_document(client, student)
    db = SessionLocal()
    try:
        db.query(DocumentSection).filter_by(document_id=document_id).update({"review_status": "confirmed"})
        db.commit()
    finally:
        db.close()

    client.post(f"/api/v1/documents/{document_id}/process", headers=student)
    after = sections_of(client, student, document_id)

    assert len(after) == 4
    assert {s["review_status"] for s in after} == {"unreviewed"}   # fresh rows


# --- Re-detection --------------------------------------------------------------------------


def test_redetection_replaces_only_sections(client, student):
    document_id, detail = processed_document(client, student)
    update_row(document_id, structure_version=None)
    assert client.get(f"/api/v1/documents/{document_id}", headers=student).json()["structure_summary"]["structure_outdated"]

    response = client.post(f"/api/v1/documents/{document_id}/structure", headers=student)

    assert response.status_code == 200
    assert [s["title"] for s in response.json()] == ["Introduction", "Aims", "Method", "Design"]
    after = client.get(f"/api/v1/documents/{document_id}", headers=student).json()
    assert after["processing_status"] == detail["processing_status"]
    assert after["processed_at"] == detail["processed_at"]
    assert after["structure_summary"]["structure_outdated"] is False


def test_redetection_conflicts_if_document_is_reprocessed_meanwhile(client, student, monkeypatch):
    document_id, _ = processed_document(client, student)
    before = sections_of(client, student, document_id)
    real = structure_service.run_detection

    def reprocessed_meanwhile(pages, bookmarks):
        update_row(document_id, processed_at=datetime.now(timezone.utc) + timedelta(seconds=1))
        return real(pages, bookmarks)

    monkeypatch.setattr(structure_service, "run_detection", reprocessed_meanwhile)
    response = client.post(f"/api/v1/documents/{document_id}/structure", headers=student)

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "DOCUMENT_CHANGED"
    assert sections_of(client, student, document_id) == before


def test_redetection_refused_while_processing(client, student):
    document_id, _ = processed_document(client, student)
    update_row(document_id, processing_status="processing", processing_started_at=datetime.now(timezone.utc))

    response = client.post(f"/api/v1/documents/{document_id}/structure", headers=student)
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "DOCUMENT_ALREADY_PROCESSING"


def test_detector_failure_keeps_pages(client, student, monkeypatch):
    def broken(pages, bookmarks):
        raise RuntimeError("simulated detector bug")

    monkeypatch.setattr(processing_service, "run_detection", broken)
    document_id, detail = processed_document(client, student)

    assert detail["processing_status"] == "completed"
    assert detail["page_summary"]["total_pages"] == 2
    assert detail["structure_summary"]["section_count"] == 0
    assert detail["structure_summary"]["structure_version"] is None
    assert detail["structure_summary"]["structure_outdated"] is True


# --- Ownership and errors ---------------------------------------------------------------------


def test_section_endpoints_errors_and_ownership(client, student):
    unprocessed = client.post(
        "/api/v1/documents/upload", headers=student,
        files={"file": ("thesis.pdf", THESIS, "application/pdf")},
    ).json()["id"]
    assert client.get(f"/api/v1/documents/{unprocessed}/sections", headers=student).status_code == 409

    document_id, _ = processed_document(client, student)
    missing = client.get(f"/api/v1/documents/{document_id}/sections/999999", headers=student)
    assert missing.json()["error"]["code"] == "SECTION_NOT_FOUND"

    other = make_student(client)
    section_id = sections_of(client, student, document_id)[0]["id"]
    for method, path in [("get", "/sections"), ("get", f"/sections/{section_id}"), ("post", "/structure")]:
        response = getattr(client, method)(f"/api/v1/documents/{document_id}{path}", headers=other)
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"


# --- Database integrity ---------------------------------------------------------------------------


def valid_section(document_id, **overrides):
    values = dict(
        document_id=document_id, parent_id=None, position=99, level=1, title="Extra",
        start_page=1, start_offset=0, end_page=1, end_offset=5, offset_exact=True,
        heading_text_source="native", detection_source="native_layout",
        confidence_score=0.9, evidence=[], review_status="unreviewed",
    )
    values.update(overrides)
    return DocumentSection(**values)


@pytest.mark.parametrize("overrides", [
    {"heading_text_source": "native", "detection_source": "ocr_text"},         # native text, OCR source
    {"heading_text_source": "ocr", "detection_source": "native_layout"},       # OCR text, layout source
    {"heading_text_source": "bookmark", "detection_source": "combined", "offset_exact": False},
    {"heading_text_source": "bookmark", "detection_source": "bookmark", "offset_exact": True},
    {"heading_text_source": "ocr", "detection_source": "ocr_text", "confidence_score": 0.9},
    {"end_offset": 0},                                                         # same page, end <= start
    {"start_page": 2, "end_page": 1},                                          # ends before it starts
    {"end_page": 99},                                                          # not a stored page
    {"confidence_score": 1.5},
    {"review_status": "approved"},
])
def test_database_rejects_invalid_sections(client, student, overrides):
    document_id, _ = processed_document(client, student)

    db = SessionLocal()
    try:
        db.add(valid_section(document_id, **overrides))
        with pytest.raises(IntegrityError):
            db.commit()
    finally:
        db.rollback()
        db.close()


def test_database_accepts_every_permitted_provenance(client, student):
    document_id, _ = processed_document(client, student)
    combinations = [
        ("native", "native_layout", True), ("ocr", "ocr_text", True), ("native", "combined", True),
        ("ocr", "combined", True), ("bookmark", "bookmark", False),
    ]
    db = SessionLocal()
    try:
        for position, (heading, detection, exact) in enumerate(combinations, start=100):
            db.add(valid_section(document_id, position=position, heading_text_source=heading,
                                 detection_source=detection, offset_exact=exact, confidence_score=0.5))
        db.commit()
    finally:
        db.close()


def test_parent_must_belong_to_the_same_document(client, student):
    first_id, _ = processed_document(client, student)
    second_id, _ = processed_document(client, student)
    foreign_parent = sections_of(client, student, first_id)[0]["id"]

    db = SessionLocal()
    try:
        db.add(valid_section(second_id, parent_id=foreign_parent, level=2))
        with pytest.raises(IntegrityError):
            db.commit()
    finally:
        db.rollback()
        db.close()


def test_deleting_document_removes_sections(client, student):
    document_id, _ = processed_document(client, student)
    client.delete(f"/api/v1/documents/{document_id}", headers=student)

    db = SessionLocal()
    try:
        assert db.query(DocumentSection).filter_by(document_id=document_id).count() == 0
    finally:
        db.close()
