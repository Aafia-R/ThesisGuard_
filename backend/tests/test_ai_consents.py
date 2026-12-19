"""CP6b consent lifecycle: grant, exact scope, staleness, expiry (UTC), revocation, races."""

import threading
from dataclasses import replace
from datetime import date, timedelta

import pytest

from backend.modules.ai_governance import consents as consent_module
from backend.modules.ai_governance.consents import DatabaseConsentChecker, grant_consent, revoke_consent
from backend.modules.ai_governance.errors import (
    ConsentNotApplicableError,
    ConsentNotFoundError,
    ConsentTextChangedError,
    DestinationNotFoundError,
    TermsChangedError,
    TermsOutdatedError,
)
from backend.shared.ai_catalog import load_catalog
from backend.shared.data_classification import DataClass
from backend.tests.governance_support import (  # noqa: F401  (fixtures)
    NOW,
    add_user,
    fresh_db,
    give_consent,
    governance_template,
    policy_for,
)

C = DataClass.CONFIDENTIAL


@pytest.fixture
def db(fresh_db):
    add_user(fresh_db, 7)
    add_user(fresh_db, 8)
    return fresh_db


def find(db, catalog=None, at=NOW, user_id=7, destination="groq_free", purpose="viva_preparation", data_class=C):
    checker = DatabaseConsentChecker(catalog or load_catalog(), session_factory=db.Session)
    return checker.find_grant(user_id=user_id, destination=destination, purpose=purpose,
                              data_class=data_class, at=at)


def grant(db, catalog=None, profile="fyp_demo", **overrides):
    catalog = catalog or load_catalog()
    args = dict(catalog=catalog, policy=policy_for(db, catalog, profile), user_id=7, destination_key="groq_free",
                purpose="viva_preparation", data_class="confidential",
                acknowledged_terms_checked=catalog.destinations["groq_free"].terms_checked,
                acknowledged_text_version=1, max_age_days=365, now=NOW, session_factory=db.Immediate)
    args.update(overrides)
    return grant_consent(**args)


def test_grant_is_idempotent_and_matches_only_its_exact_scope(db):
    first, created = grant(db)
    again, created_again = grant(db)
    assert created and not created_again and again.id == first.id
    assert find(db).id == first.id
    assert find(db, user_id=8) is None
    assert find(db, purpose="thesis_analysis") is None
    assert find(db, data_class=DataClass.PERSONAL) is None
    assert find(db, destination="gemini_free") is None


def test_expiry_is_an_exact_utc_boundary(db):
    consent, _ = grant(db)
    assert consent.expires_at == NOW + timedelta(days=365)
    assert find(db, at=consent.expires_at - timedelta(seconds=1)) is not None
    assert find(db, at=consent.expires_at) is None
    # Granting again after expiry ends the old row AT its expiry time, then inserts.
    renewed, created = grant(db, now=consent.expires_at + timedelta(days=3))
    assert created and renewed.id != consent.id
    assert db.rows("SELECT end_reason, ended_at = expires_at FROM ai_consents WHERE id = ?", consent.id) \
        == [("expired", 1)]


def test_changed_terms_facts_or_wording_make_consent_stale(db, monkeypatch):
    consent, _ = grant(db)
    catalog = load_catalog()
    groq = catalog.destinations["groq_free"]

    catalog.destinations["groq_free"] = replace(groq, terms_checked=date(2026, 11, 23))
    assert find(db, catalog) is None
    renewed, created = grant(db, catalog, acknowledged_terms_checked=date(2026, 11, 23),
                             now=NOW + timedelta(hours=1))
    assert created
    assert db.rows("SELECT end_reason, ended_at FROM ai_consents WHERE id = ?", consent.id) \
        == [("terms_changed", "2026-11-24 13:00:00.000000")]    # first detection time

    assert find(db, catalog).id == renewed.id
    catalog.destinations["groq_free"] = replace(catalog.destinations["groq_free"], human_review=True)
    assert find(db, catalog) is None                             # same date, different facts
    _, created = grant(db, catalog, acknowledged_terms_checked=date(2026, 11, 23),
                       now=NOW + timedelta(hours=2))
    assert created
    assert db.rows("SELECT end_reason FROM ai_consents WHERE id = ?", renewed.id) == [("facts_changed",)]


def test_changed_consent_wording_makes_consent_stale(db, monkeypatch):
    consent, _ = grant(db)
    assert find(db).id == consent.id
    monkeypatch.setattr(consent_module, "CONSENT_TEXT_VERSION", 2)
    assert find(db) is None
    _, created = grant(db, acknowledged_text_version=2, now=NOW + timedelta(minutes=1))
    assert created
    assert db.rows("SELECT end_reason FROM ai_consents WHERE id = ?", consent.id) == [("text_changed",)]


def test_consent_requires_the_facts_and_wording_that_were_shown(db):
    with pytest.raises(TermsChangedError):
        grant(db, acknowledged_terms_checked=date(2026, 1, 1))
    with pytest.raises(ConsentTextChangedError):
        grant(db, acknowledged_text_version=2)


def test_consent_is_refused_where_it_would_have_no_effect(db):
    with pytest.raises(ConsentNotApplicableError):
        grant(db, profile="default")           # default profile never sends confidential data to groq
    with pytest.raises(DestinationNotFoundError):
        grant(db, destination_key="nowhere")
    with pytest.raises(DestinationNotFoundError):
        grant(db, destination_key="fake")      # the test destination is not consentable
    catalog = load_catalog()
    catalog.destinations["groq_free"] = replace(catalog.destinations["groq_free"], terms_checked=date(2026, 1, 1))
    with pytest.raises(TermsOutdatedError):
        grant(db, catalog, acknowledged_terms_checked=date(2026, 1, 1))


def test_simultaneous_grants_create_exactly_one_consent(db):
    start, results = threading.Barrier(6), []

    def worker():
        start.wait()
        results.append(grant(db))

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sum(created for _, created in results) == 1
    assert len({consent.id for consent, _ in results}) == 1
    assert db.scalar("SELECT COUNT(*) FROM ai_consents") == 1


def test_revocation_is_owner_only_final_and_keeps_history(db):
    consent, _ = grant(db)
    db.raw().execute(
        "INSERT INTO ai_call_records (request_id, attempt_no, attempt_kind, user_id, consent_id, consent_required, "
        "task, task_version, purpose, data_class, profile, destination, destination_plan, model_key, "
        "provider_model, terms_checked, terms_url, facts_fingerprint, status, usage_day, reserved_input_tokens, "
        "reserved_output_tokens, fields_sent, created_at) VALUES (?, 1, 'initial', 7, ?, 1, 't', 1, "
        "'viva_preparation', 'confidential', 'fyp_demo', 'groq_free', 'free', 'm', 'pm', '2026-11-22', 'u', ?, "
        "'authorized', '2026-11-24', 1, 1, '{}', '2026-11-24 12:00:00.000000')",
        ("c" * 32, consent.id, consent.facts_fingerprint))
    with pytest.raises(ConsentNotFoundError):
        revoke_consent(user_id=8, consent_id=consent.id, now=NOW, session_factory=db.Immediate)
    assert find(db) is not None

    revoked = revoke_consent(user_id=7, consent_id=consent.id, now=NOW + timedelta(minutes=5),
                             session_factory=db.Immediate)
    again = revoke_consent(user_id=7, consent_id=consent.id, now=NOW + timedelta(hours=1),
                           session_factory=db.Immediate)
    assert revoked.end_reason == again.end_reason == "revoked" and again.ended_at == revoked.ended_at
    assert find(db) is None
    assert db.rows("SELECT consent_id FROM ai_call_records") == [(consent.id,)]   # history kept
    renewed, created = grant(db, now=NOW + timedelta(hours=2))
    assert created and renewed.id != consent.id
    with pytest.raises(ConsentNotFoundError):
        revoke_consent(user_id=7, consent_id=999, now=NOW, session_factory=db.Immediate)


def test_account_deletion_removes_consents(db):
    give_consent(db)
    db.raw().execute("DELETE FROM users WHERE id = 7")
    assert db.scalar("SELECT COUNT(*) FROM ai_consents") == 0
