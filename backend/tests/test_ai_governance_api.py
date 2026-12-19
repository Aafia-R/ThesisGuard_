"""CP6b API: /ai destinations, consents, usage, transmissions; document availability."""

import re
from pathlib import Path

import pytest
from sqlalchemy import text

from backend.config import settings
from backend.database.connection import engine
from backend.main import app
from backend.modules.ai_governance.routes import get_policy
from backend.modules.ai_governance.service import get_ai_catalog
from backend.policy.engine import PolicyEngine
from backend.tests.ai_support import TODAY
from backend.tests.pdf_factory import make_valid_pdf
from backend.tests.test_documents import cleanup_user, create_authenticated_user, upload

BACKEND = Path(__file__).resolve().parents[1]
AI = "/api/v1/ai"


@pytest.fixture
def fyp_demo(monkeypatch):
    """The relaxed profile (confidential data may go to free tiers WITH consent); terms dated as in CP5 tests."""
    monkeypatch.setattr(settings, "data_policy_profile", "fyp_demo")
    app.dependency_overrides[get_policy] = lambda: PolicyEngine(
        catalog=get_ai_catalog(), profile="fyp_demo", today=TODAY)
    yield
    app.dependency_overrides.pop(get_policy, None)


@pytest.fixture
def student(client):
    email, headers = create_authenticated_user(client)
    yield headers
    cleanup_user(email)


@pytest.fixture
def other_student(client):
    email, headers = create_authenticated_user(client)
    yield headers
    cleanup_user(email)


def user_id(client, headers):
    return client.get("/api/v1/users/me", headers=headers).json()["id"]


def consent_body(**overrides):
    body = {"destination": "groq_free", "purpose": "viva_preparation", "data_class": "confidential",
            "acknowledged_terms_checked": get_ai_catalog().destinations["groq_free"].terms_checked.isoformat(),
            "acknowledged_text_version": 1}
    body.update(overrides)
    return body


@pytest.mark.parametrize("method, path", [
    ("get", f"{AI}/destinations"), ("get", f"{AI}/consents"), ("post", f"{AI}/consents"),
    ("delete", f"{AI}/consents/1"), ("get", f"{AI}/usage"), ("get", f"{AI}/transmissions"),
    ("patch", "/api/v1/documents/1/availability"),
])
def test_every_endpoint_requires_authentication(client, method, path):
    response = getattr(client, method)(path)
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "NOT_AUTHENTICATED"


def test_destinations_show_facts_and_consent_options_but_never_the_test_fake(client, student):
    destinations = client.get(f"{AI}/destinations", headers=student).json()
    keys = {d["key"] for d in destinations}
    assert "fake" not in keys and {"groq_free", "gemini_free", "ollama_local"} <= keys
    groq = next(d for d in destinations if d["key"] == "groq_free")
    assert groq["consent_text_version"] == 1 and len(groq["facts_fingerprint"]) == 64
    assert len(groq["options"]) == 4
    assert all(o["consent_status"] == "none" and o["consent_required"] for o in groq["options"])
    # Default profile: confidential data may not go to a free tier at all.
    assert not any(o["allowed_by_profile"] for o in groq["options"])
    assert "cannot be recalled" in groq["options"][0]["text"]


def test_consent_grant_list_and_revoke(client, student, other_student, fyp_demo):
    created = client.post(f"{AI}/consents", headers=student, json=consent_body())
    assert created.status_code == 201 and created.json()["status"] == "active"
    consent_id = created.json()["id"]
    again = client.post(f"{AI}/consents", headers=student, json=consent_body())
    assert again.status_code == 200 and again.json()["id"] == consent_id

    groq = next(d for d in client.get(f"{AI}/destinations", headers=student).json() if d["key"] == "groq_free")
    option = next(o for o in groq["options"] if o["purpose"] == "viva_preparation" and o["data_class"] == "confidential")
    assert option["consent_status"] == "active" and option["consent_id"] == consent_id and option["allowed_by_profile"]

    assert client.get(f"{AI}/consents", headers=other_student).json() == []
    stolen = client.delete(f"{AI}/consents/{consent_id}", headers=other_student)
    assert stolen.status_code == 404 and stolen.json()["error"]["code"] == "AI_CONSENT_NOT_FOUND"

    revoked = client.delete(f"{AI}/consents/{consent_id}", headers=student)
    assert revoked.status_code == 200
    assert revoked.json()["consent"]["status"] == "ended" and revoked.json()["consent"]["end_reason"] == "revoked"
    assert "cannot be recalled" in revoked.json()["notice"]
    assert client.delete(f"{AI}/consents/{consent_id}", headers=student).status_code == 200    # idempotent
    listed = client.get(f"{AI}/consents", headers=student).json()
    assert [c["status"] for c in listed] == ["ended"]


@pytest.mark.parametrize("overrides, status, code", [
    ({"purpose": "diagnostics"}, 422, "VALIDATION_ERROR"),
    ({"data_class": "synthetic"}, 422, "VALIDATION_ERROR"),
    ({"acknowledged_terms_checked": "2026-02-30"}, 422, "VALIDATION_ERROR"),
    ({"acknowledged_text_version": 0}, 422, "VALIDATION_ERROR"),
    ({"user_id": 1}, 422, "VALIDATION_ERROR"),                       # the user always comes from the token
    ({"acknowledged_terms_checked": "2026-01-01"}, 409, "AI_TERMS_CHANGED"),
    ({"acknowledged_text_version": 2}, 409, "AI_CONSENT_TEXT_CHANGED"),
    ({"destination": "nowhere"}, 404, "AI_DESTINATION_NOT_FOUND"),
    ({"destination": "fake"}, 404, "AI_DESTINATION_NOT_FOUND"),
])
def test_consent_validation(client, student, fyp_demo, overrides, status, code):
    response = client.post(f"{AI}/consents", headers=student, json=consent_body(**overrides))
    assert response.status_code == status
    assert response.json()["error"]["code"] == code


def test_consent_that_the_profile_would_never_use_is_refused(client, student):
    response = client.post(f"{AI}/consents", headers=student, json=consent_body())
    assert response.status_code == 409 and response.json()["error"]["code"] == "AI_CONSENT_NOT_APPLICABLE"


def test_usage_shows_only_the_students_own_numbers(client, student):
    usage = client.get(f"{AI}/usage", headers=student).json()
    assert usage["requests_used"] == 0 and usage["tokens_used"] == 0
    assert usage["request_limit"] == settings.ai_user_daily_request_limit
    assert usage["resets_at"].endswith("T00:00:00Z")
    assert set(usage) == {"day", "resets_at", "requests_used", "tokens_used", "request_limit", "token_limit",
                          "service_limit_reached", "model_limits"}


# --- Transmission history ---------------------------------------------------------------------------------


def seed_records(owner_id, count, prefix):
    with engine.begin() as connection:
        for n in range(count):
            connection.execute(text(
                "INSERT INTO ai_call_records (request_id, attempt_no, attempt_kind, user_id, consent_required, "
                "task, task_version, purpose, data_class, profile, destination, destination_plan, model_key, "
                "provider_model, terms_checked, terms_url, facts_fingerprint, status, usage_day, "
                "reserved_input_tokens, reserved_output_tokens, fields_sent, created_at) VALUES "
                "(:rid, 1, 'initial', :uid, 0, 'task', 1, 'viva_preparation', 'synthetic', 'default', "
                "'groq_free', 'free', 'm', 'pm', '2026-11-22', 'https://terms', :fp, 'authorized', "
                "'2026-11-24', 10, 100, '{\"pages\": 1}', '2026-11-24 12:00:00.000000')"),
                {"rid": f"{prefix}{n:031x}"[:32], "uid": owner_id, "fp": "f" * 64})


def test_transmission_history_is_paginated_private_and_stable(client, student, other_student):
    me, other = user_id(client, student), user_id(client, other_student)
    seed_records(me, 5, "a")
    seed_records(other, 2, "b")
    seed_records(None, 1, "c")

    page = client.get(f"{AI}/transmissions?limit=2", headers=student).json()
    ids = [item["id"] for item in page["items"]]
    assert len(ids) == 2 and ids == sorted(ids, reverse=True) and page["next_before_id"] == ids[-1]
    assert set(page["items"][0]) == {
        "id", "request_id", "created_at", "completed_at", "task", "purpose", "destination", "destination_plan",
        "model", "data_class", "attempt_no", "attempt_kind", "consent_id", "status", "transmitted", "outcome",
        "charged_requests", "charged_tokens", "terms_checked", "terms_url", "fields_sent"}

    # Retention deletes the OLDEST of my records while I am paging: nothing repeats or shifts.
    with engine.begin() as connection:
        oldest = connection.execute(text("SELECT MIN(id) FROM ai_call_records WHERE user_id = :u"), {"u": me}).scalar()
        connection.execute(text("DELETE FROM ai_call_records WHERE id = :id"), {"id": oldest})

    seen, cursor = list(ids), page["next_before_id"]
    while cursor is not None:
        page = client.get(f"{AI}/transmissions?limit=2&before_id={cursor}", headers=student).json()
        seen += [item["id"] for item in page["items"]]
        cursor = page["next_before_id"]
    assert len(seen) == len(set(seen)) == 4 and seen == sorted(seen, reverse=True)

    others = client.get(f"{AI}/transmissions", headers=other_student).json()["items"]
    assert len(others) == 2 and not set(seen) & {item["id"] for item in others}
    # Another user's id as a cursor reveals nothing: it is just an upper bound on MY rows.
    foreign = client.get(f"{AI}/transmissions?before_id={others[0]['id']}", headers=student).json()["items"]
    assert all(item["id"] in seen for item in foreign)


@pytest.mark.parametrize("query", ["limit=0", "limit=101", "limit=abc", "before_id=0", "before_id=-5",
                                   f"before_id={2**63}"])
def test_transmission_paging_parameters_are_validated(client, student, query):
    response = client.get(f"{AI}/transmissions?{query}", headers=student)
    assert response.status_code == 422 and response.json()["error"]["code"] == "VALIDATION_ERROR"


# --- Availability declaration ----------------------------------------------------------------------------


def test_availability_declaration_is_owner_only_and_never_lowers_the_class(client, student, other_student):
    document = upload(client, student, make_valid_pdf()).json()
    assert document["availability_declaration"] == "none" and document["availability_updated_at"] is None
    assert document["effective_data_class"] == "confidential"
    path = f"/api/v1/documents/{document['id']}/availability"

    declared = client.patch(path, headers=student, json={"declaration": "declared_published"}).json()
    assert declared["availability_declaration"] == "declared_published"
    assert declared["effective_data_class"] == "confidential" and declared["availability_updated_at"]

    repeated = client.patch(path, headers=student, json={"declaration": "declared_published"}).json()
    assert repeated["availability_updated_at"] == declared["availability_updated_at"]     # unchanged

    withdrawn = client.patch(path, headers=student, json={"declaration": "none"}).json()
    assert withdrawn["availability_declaration"] == "none"
    assert withdrawn["availability_updated_at"] is not None                               # not reset to null
    assert withdrawn["availability_updated_at"] >= declared["availability_updated_at"]
    assert withdrawn["effective_data_class"] == "confidential"

    detail = client.get(f"/api/v1/documents/{document['id']}", headers=student).json()
    assert detail["availability_declaration"] == "none" and detail["effective_data_class"] == "confidential"

    stolen = client.patch(path, headers=other_student, json={"declaration": "declared_published"})
    assert stolen.status_code == 404
    for body in ({"declaration": "public"}, {"declaration": None}, {}, {"declaration": "none", "extra": 1}):
        assert client.patch(path, headers=student, json=body).status_code == 422


def test_ai_and_policy_code_never_read_the_declaration():
    offenders = [
        str(path.relative_to(BACKEND))
        for folder in ("ai", "policy") for path in (BACKEND / folder).rglob("*.py")
        if re.search(r"availability_declaration|availability_updated_at", path.read_text(encoding="utf-8"))
    ]
    assert offenders == []
