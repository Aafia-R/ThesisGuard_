"""
CP7 stages C/D: chunks written with pages and sections, fingerprints and the
version rules, per-document BM25 search, the owner-only endpoints.
All through the real processing pipeline on the temporary test database.
"""

import hashlib
import logging
from uuid import uuid4

import pytest
from sqlalchemy import select, text

from backend.database.connection import SessionLocal, engine
from backend.modules.documents import page_text
from backend.modules.documents.models import DocumentPage, ThesisDocument
from backend.modules.documents.processors import pdf_processor
from backend.modules.retrieval import cache, chunking
from backend.modules.retrieval.bm25 import BM25Index, boilerplate_lines, index_text, stem, tokenize
from backend.modules.retrieval.chunking import PageText
from backend.modules.retrieval.models import DocumentChunk, DocumentChunkSet
from backend.tests.thesis_fixtures import ROBOT, VIVA

API = "/api/v1/documents"


@pytest.fixture(autouse=True)
def no_ocr(monkeypatch):
    monkeypatch.setattr(pdf_processor, "resolve_tesseract_cmd", lambda configured: None)


def make_student(client):
    email = f"retrieval_{uuid4().hex}@example.com"
    client.post("/api/v1/auth/register", json={"email": email, "password": "securepassword123"})
    token = client.post("/api/v1/auth/login", json={"email": email, "password": "securepassword123"}).json()
    return {"Authorization": f"Bearer {token['access_token']}"}


@pytest.fixture
def student(client):
    return make_student(client)


def upload_and_process(client, headers, pdf):
    document_id = client.post(f"{API}/upload", headers=headers,
                              files={"file": ("thesis.pdf", pdf, "application/pdf")}).json()["id"]
    response = client.post(f"{API}/{document_id}/process", headers=headers)
    assert response.status_code == 200, response.text
    return document_id


def document_row(document_id):
    with SessionLocal() as db:
        return db.get(ThesisDocument, document_id)


def chunk_rows(document_id):
    with SessionLocal() as db:
        return list(db.scalars(select(DocumentChunk).where(DocumentChunk.document_id == document_id)
                               .order_by(DocumentChunk.chunk_index)))


def chunk_set(document_id):
    with SessionLocal() as db:
        return db.get(DocumentChunkSet, document_id)


def search(client, headers, document_id, q, **params):
    return client.post(f"{API}/{document_id}/search", headers=headers, json={"q": q, **params})


# --- BM25 building blocks -------------------------------------------------------------------


def test_stemming_and_tokenizing_are_predictable():
    assert {stem(w) for w in ("sample", "samples", "sampled", "sampling")} == {"sampl"}
    assert stem("studies") == "study" and stem("analysis") == "analysis" and stem("bus") == "bus"
    assert tokenize("The student's ＲＥＳＵＬＴＳ, and the results!") == ["student", "result", "result"]
    assert tokenize("the and of") == []


def test_boilerplate_and_hyphenation_are_cleaned_for_indexing_only():
    pages = ["Header Line\nBody one", "Header Line\nBody two", "Header Line\nBody three", "Other"]
    boiler = boilerplate_lines(pages)
    assert boiler == frozenset({"Header Line"})
    assert index_text("Header Line\nAn experi-\nment ran.", boiler) == "An experiment ran."


def test_bm25_scores_only_matching_documents_and_prefers_specific_terms():
    index = BM25Index([tokenize("sampling of students"), tokenize("results of students"), tokenize("other")])
    scores = index.scores(tokenize("sampling students"))
    assert scores[0] > scores[1] > 0 and scores[2] == 0
    assert all(value >= 0 for value in index.idf.values())


# --- Processing writes fingerprints and chunks atomically ---------------------------------------


def test_processing_builds_a_current_index_that_covers_every_character(client, student):
    document_id = upload_and_process(client, student, VIVA.pdf())
    document = document_row(document_id)
    assert len(document.content_fingerprint) == 64 and len(document.structure_fingerprint) == 64
    status = client.get(f"{API}/{document_id}/index", headers=student).json()
    assert status["status"] == "current" and status["chunk_count"] > 5
    assert status["chunks_by_kind"]["references"] == 1 and "front_matter" in status["chunks_by_kind"]

    with SessionLocal() as db:
        pages = list(db.scalars(select(DocumentPage).where(DocumentPage.document_id == document_id)))
        page_texts = [PageText(page.page_number, page.text) for page in pages]
    rows = chunk_rows(document_id)
    texts = {page.page_number: page.text for page in page_texts}
    for row in rows:                                  # every chunk still matches its recorded hash
        assert hashlib.sha256(chunking.chunk_text([tuple(s) for s in row.segments], texts)
                              .encode()).hexdigest() == row.text_sha256
    covered = sum(r.eligible_char_count for r in rows)
    assert covered == sum(1 for p in page_texts for c in p.text if not c.isspace())
    assert {r.content_fingerprint for r in rows} == {document.content_fingerprint}


def test_search_finds_the_relevant_passage_with_exact_offsets(client, student):
    document_id = upload_and_process(client, student, VIVA.pdf())
    response = search(client, student, document_id, "how were participants recruited sampling")
    assert response.status_code == 200
    top = response.json()["results"][0]
    assert top["section_label"].endswith("Participants") and top["section_type"] == "methodology"
    assert "sampling" in top["snippet"]
    with SessionLocal() as db:
        page = db.scalar(select(DocumentPage).where(DocumentPage.document_id == document_id,
                                                    DocumentPage.page_number == top["segments"][0]["page_number"]))
        segment = top["segments"][0]
        assert VIVA.facts["sampling"] in page.text[segment["start_offset"]:segment["end_offset"]]


def test_references_and_front_matter_are_excluded_unless_requested(client, student):
    document_id = upload_and_process(client, student, VIVA.pdf())
    default = search(client, student, document_id, "Smith anxiety written examinations journal").json()["results"]
    assert all(hit["kind"] != "references" for hit in default)
    with_refs = search(client, student, document_id, "Smith anxiety written examinations journal",
                       kinds=["references"]).json()["results"]
    assert with_refs and all(hit["kind"] == "references" for hit in with_refs)


def test_running_headers_do_not_make_every_chunk_match(client, student):
    document_id = upload_and_process(client, student, VIVA.pdf())
    # "2026" occurs only in the running header, which is on every page: it is
    # boilerplate and is not indexed, so it matches nothing.
    assert search(client, student, document_id, "2026", k=50).json()["results"] == []


def test_another_documents_vocabulary_never_changes_a_ranking(client, student):
    document_id = upload_and_process(client, student, VIVA.pdf())
    before = search(client, student, document_id, "confidence questionnaire scale").json()
    other = make_student(client)
    for _ in range(2):
        upload_and_process(client, other, VIVA.pdf())          # many documents sharing the terms
    upload_and_process(client, other, ROBOT.pdf())
    cache.clear()
    after = search(client, student, document_id, "confidence questionnaire scale").json()
    assert after == before


# --- Version rules ------------------------------------------------------------------------------


def test_failed_reprocessing_keeps_the_previous_index_and_fingerprints(client, student, monkeypatch):
    document_id = upload_and_process(client, student, VIVA.pdf())
    before = (document_row(document_id).content_fingerprint, [r.text_sha256 for r in chunk_rows(document_id)])

    def broken(**kwargs):
        raise RuntimeError("extraction crashed")

    monkeypatch.setattr(pdf_processor, "process_pdf", broken)
    assert client.post(f"{API}/{document_id}/process", headers=student).status_code == 500
    after = (document_row(document_id).content_fingerprint, [r.text_sha256 for r in chunk_rows(document_id)])
    assert after == before
    assert client.get(f"{API}/{document_id}/index", headers=student).json()["status"] == "current"


def test_reprocessing_identical_text_keeps_the_content_fingerprint(client, student):
    document_id = upload_and_process(client, student, VIVA.pdf())
    first = document_row(document_id)
    assert client.post(f"{API}/{document_id}/process", headers=student).status_code == 200
    second = document_row(document_id)
    assert second.processed_at != first.processed_at
    assert (second.content_fingerprint, second.structure_fingerprint) == \
           (first.content_fingerprint, first.structure_fingerprint)


def test_redetection_rebuilds_chunks_and_keeps_the_content_fingerprint(client, student):
    document_id = upload_and_process(client, student, VIVA.pdf())
    first = document_row(document_id)
    ids_before = [r.id for r in chunk_rows(document_id)]
    assert client.post(f"{API}/{document_id}/structure", headers=student).status_code == 200
    second = document_row(document_id)
    assert second.content_fingerprint == first.content_fingerprint
    assert second.structure_fingerprint == first.structure_fingerprint        # same detection result
    assert [r.id for r in chunk_rows(document_id)] != ids_before              # rebuilt in that transaction
    assert client.get(f"{API}/{document_id}/index", headers=student).json()["status"] == "current"


def test_chunking_failure_does_not_fail_processing(client, student, monkeypatch):
    def broken(*args, **kwargs):
        raise chunking.ChunkingError("simulated")

    monkeypatch.setattr("backend.modules.retrieval.index_builder.build_chunks", broken)
    document_id = upload_and_process(client, student, VIVA.pdf())
    assert chunk_set(document_id).status == "failed" and chunk_rows(document_id) == []
    response = search(client, student, document_id, "sampling")
    assert response.status_code == 409 and response.json()["error"]["details"]["reason"] == "failed"
    monkeypatch.setattr("backend.modules.retrieval.index_builder.build_chunks", chunking.build_chunks)
    assert client.post(f"{API}/{document_id}/index", headers=student).json()["status"] == "current"


def test_legacy_documents_and_old_chunker_versions_need_a_rebuild(client, student):
    document_id = upload_and_process(client, student, VIVA.pdf())
    original = document_row(document_id).content_fingerprint
    with engine.begin() as connection:
        connection.execute(text("UPDATE document_chunk_sets SET chunker_version = 99 WHERE document_id = :d"),
                           {"d": document_id})
    assert client.get(f"{API}/{document_id}/index", headers=student).json()["status"] == "stale"
    assert search(client, student, document_id, "sampling").status_code == 409

    with engine.begin() as connection:                      # a document from before CP7
        connection.execute(text("DELETE FROM document_chunk_sets WHERE document_id = :d"), {"d": document_id})
        connection.execute(text("DELETE FROM document_chunks WHERE document_id = :d"), {"d": document_id})
        connection.execute(text("UPDATE thesis_documents SET content_fingerprint = NULL, "
                                "structure_fingerprint = NULL WHERE id = :d"), {"d": document_id})
    assert client.get(f"{API}/{document_id}/index", headers=student).json()["status"] == "missing"
    rebuilt = client.post(f"{API}/{document_id}/index", headers=student).json()
    assert rebuilt["status"] == "current"
    assert document_row(document_id).content_fingerprint == original
    assert search(client, student, document_id, "sampling").status_code == 200


def test_a_canonical_text_policy_change_makes_the_index_stale(client, student, monkeypatch):
    document_id = upload_and_process(client, student, VIVA.pdf())
    cache.clear()
    monkeypatch.setattr(page_text, "CANONICAL_TEXT_VERSION", 2)
    response = search(client, student, document_id, "sampling")
    assert response.status_code == 409 and response.json()["error"]["details"]["reason"] == "stale"


# --- API safety ---------------------------------------------------------------------------------


def test_search_and_index_endpoints_are_owner_only(client, student):
    document_id = upload_and_process(client, student, VIVA.pdf())
    stranger = make_student(client)
    assert search(client, stranger, document_id, "sampling").status_code == 404
    assert client.get(f"{API}/{document_id}/index", headers=stranger).status_code == 404
    assert client.post(f"{API}/{document_id}/index", headers=stranger).status_code == 404
    assert client.post(f"{API}/{document_id}/search", json={"q": "x"}).status_code == 401


@pytest.mark.parametrize("params, code", [
    ({"q": ""}, "VALIDATION_ERROR"), ({"q": "x" * 501}, "VALIDATION_ERROR"),
    ({"q": "sampling", "k": 0}, "VALIDATION_ERROR"), ({"q": "sampling", "k": 51}, "VALIDATION_ERROR"),
    ({"q": "sampling", "kinds": ["secret"]}, "VALIDATION_ERROR"), ({"q": "sampling", "kinds": "body"}, "VALIDATION_ERROR"),
    ({"q": "sampling", "kinds": ["body"] * 11}, "VALIDATION_ERROR"), ({"q": "sampling", "extra": 1}, "VALIDATION_ERROR"),
    ({"k": 5}, "VALIDATION_ERROR"), ({"q": 123}, "VALIDATION_ERROR"), ({"q": "the and of !!"}, "QUERY_HAS_NO_TERMS"),
    ({"q": 'NEAR("x" OR y) AND body:z'}, None),         # FTS-style syntax is just words here
])
def test_query_validation(client, student, params, code):
    document_id = upload_and_process(client, student, VIVA.pdf())
    response = client.post(f"{API}/{document_id}/search", headers=student, json=params)
    if code is None:
        assert response.status_code == 200
    else:
        assert response.status_code == 422 and response.json()["error"]["code"] == code
        if isinstance(params.get("q"), str) and len(params["q"]) > 3:
            assert params["q"] not in response.text                  # rejected safely: never echoed


def test_search_terms_are_never_accepted_in_the_url(client, student):
    document_id = upload_and_process(client, student, VIVA.pdf())
    response = client.get(f"{API}/{document_id}/search", headers=student, params={"q": "sampling"})
    assert response.status_code == 405                               # no GET search exists any more
    assert "sampling" not in response.text


def test_unprocessed_and_oversized_ids(client, student):
    document_id = client.post(f"{API}/upload", headers=student,
                              files={"file": ("t.pdf", VIVA.pdf(), "application/pdf")}).json()["id"]
    assert search(client, student, document_id, "x").status_code == 409
    assert search(client, student, 2**64, "x").status_code == 422


def test_deleting_a_document_removes_its_chunks(client, student):
    document_id = upload_and_process(client, student, VIVA.pdf())
    assert search(client, student, document_id, "sampling").status_code == 200
    assert client.delete(f"{API}/{document_id}", headers=student).status_code == 204
    assert chunk_rows(document_id) == [] and chunk_set(document_id) is None
    assert not any(key[0] == document_id for key in cache._entries)


def test_bm25_matches_the_okapi_formula_exactly():
    import math
    docs = [["sampl", "student", "student"], ["result"], ["student", "result", "data", "data"]]
    index = BM25Index(docs)
    n, avg = 3, (3 + 1 + 4) / 3

    def idf(df):
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def term(tf, length, df):
        return idf(df) * tf * 2.2 / (tf + 1.2 * (1 - 0.75 + 0.75 * length / avg))

    expected = [term(1, 3, 1) + term(2, 3, 2), 0.0, term(1, 4, 2)]
    assert index.scores(["sampl", "student"]) == pytest.approx(expected)


def test_a_lost_processing_lease_leaves_the_previous_chunks_untouched(client, student):
    from datetime import datetime, timezone
    from backend.modules.documents.repository import save_processing_result
    document_id = upload_and_process(client, student, VIVA.pdf())
    before = ([r.text_sha256 for r in chunk_rows(document_id)], chunk_set(document_id).built_at)
    document = document_row(document_id)
    with SessionLocal() as db:
        saved = save_processing_result(
            db, document_id=document_id, stored_filename=document.stored_filename,
            started_at=datetime(2000, 1, 1, tzinfo=timezone.utc),          # not this run's lease
            pages=[], output_path="x", processed_at=datetime.now(timezone.utc), derived=None)
    assert saved is False
    assert ([r.text_sha256 for r in chunk_rows(document_id)], chunk_set(document_id).built_at) == before



def test_unexpected_indexing_errors_never_log_thesis_text(client, student, monkeypatch, caplog):
    """L-d: an unexpected chunking error whose message quotes thesis text is logged by type only."""
    secret = VIVA.facts["sampling"]

    def leaky(*args, **kwargs):
        raise ValueError(f"cannot split {secret!r}")

    monkeypatch.setattr("backend.modules.retrieval.index_builder.build_chunks", leaky)
    with caplog.at_level(logging.DEBUG):
        document_id = upload_and_process(client, student, VIVA.pdf())
    assert chunk_set(document_id).status == "failed"
    assert secret not in caplog.text and "cannot split" not in caplog.text
    assert "ValueError" in caplog.text
    assert all(record.exc_info is None for record in caplog.records if record.name.endswith("index_builder"))


def test_unexpected_fingerprint_errors_propagate_without_thesis_text(client, student, monkeypatch, caplog):
    """L-d: errors before chunking still fail processing, but the logged traceback carries no content."""
    secret = VIVA.facts["sampling"]

    def leaky(*args, **kwargs):
        raise ValueError(f"bad page {secret!r}")

    monkeypatch.setattr("backend.modules.retrieval.index_builder.structure_records", leaky)
    with caplog.at_level(logging.DEBUG):
        document_id = client.post(f"{API}/upload", headers=student,
                                  files={"file": ("t.pdf", VIVA.pdf(), "application/pdf")}).json()["id"]
        response = client.post(f"{API}/{document_id}/process", headers=student)
    assert response.status_code >= 400
    assert secret not in caplog.text and "bad page" not in caplog.text
    assert "builtins.ValueError at" in caplog.text and "index_builder.py" in caplog.text   # type + location
    assert all(record.exc_info is None for record in caplog.records)
