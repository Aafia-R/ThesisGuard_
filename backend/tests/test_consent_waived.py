"""
Per-user consent switched off (REQUIRE_AI_CONSENT=false, the default since 2026-12-04).

The rest of the suite runs with REQUIRE_AI_CONSENT=true (see conftest.py). These tests
check that switching consent off removes ONLY the consent step: the profile allow-lists,
unknown destinations/purposes, terms freshness and the diagnostics rule still apply.
"""

from datetime import timedelta

from backend.ai.setup import build_policy_engine
from backend.config import Settings
from backend.policy.engine import PolicyEngine
from backend.shared.ai_catalog import load_catalog
from backend.shared.data_classification import DataClass
from backend.tests.ai_support import TODAY

C, P, S = DataClass.CONFIDENTIAL, DataClass.PERSONAL, DataClass.SYNTHETIC


def engine(profile="fyp_demo", today=TODAY):
    return PolicyEngine(catalog=load_catalog(), profile=profile, consent_waived=True, today=today)


def decide(e, destination, data_class, purpose="thesis_analysis"):
    return e.authorize(destination=destination, data_class=data_class, purpose=purpose, user_id=1)


def test_consent_is_off_by_default_in_settings():
    # (The test environment sets REQUIRE_AI_CONSENT=true, so read the declared default.)
    assert Settings.model_fields["require_ai_consent"].default is False


def test_build_policy_engine_follows_the_setting():
    catalog = load_catalog()
    base = Settings(jwt_secret_key="x" * 32)
    relaxed = base.model_copy(update={"require_ai_consent": False})
    assert build_policy_engine(relaxed, catalog).consent_waived is True
    strict = base.model_copy(update={"require_ai_consent": True})
    assert build_policy_engine(strict, catalog).consent_waived is False


def test_allowed_sends_need_no_consent_record():
    e = engine("fyp_demo")
    for destination in ("gemini_free", "groq_free", "ollama_local"):
        for data_class in (P, C):
            decision = decide(e, destination, data_class)
            assert decision.outcome == "allow", (destination, data_class)
            assert decision.reason == "consent_waived"
            assert decision.consent_id is None


def test_profile_allow_lists_still_apply():
    # The privacy-first "default" profile never allows thesis content to free cloud tiers.
    e = engine("default")
    for destination in ("gemini_free", "groq_free"):
        for data_class in (P, C):
            assert decide(e, destination, data_class).outcome == "deny"


def test_other_rules_still_apply():
    e = engine("fyp_demo")
    assert decide(e, "no_such_destination", C).reason == "unknown_destination"
    assert decide(e, "groq_free", C, purpose="something_else").reason == "unknown_purpose"
    assert decide(e, "groq_free", C, purpose="diagnostics").reason == "diagnostics_synthetic_only"
    stale = engine("fyp_demo", today=TODAY + timedelta(days=3650))
    assert decide(stale, "groq_free", C).reason == "privacy_facts_outdated"


def test_startup_warning_says_consent_is_off():
    warnings = engine("fyp_demo").startup_warnings()
    assert len(warnings) == 1 and "REQUIRE_AI_CONSENT=false" in warnings[0]


def test_literature_search_no_longer_needs_the_acknowledgement():
    from backend.modules.literature.schemas import SearchRequest

    assert SearchRequest(queries=["graph neural networks"]).acknowledge_topic_disclosure is True


# --- Through the real authorisation transaction on a migrated database -----------------------

from backend.ai.service import Actor  # noqa: E402
from backend.tests.ai_support import draft_input  # noqa: E402
from backend.tests.governance_support import (  # noqa: E402,F401  (fixtures)
    add_user,
    fresh_db,
    governance_template,
    governed_service,
    ok_response,
)


def test_a_real_call_is_sent_and_recorded_without_any_consent_record(fresh_db):
    add_user(fresh_db, 7)
    service, seen, gate = governed_service(fresh_db, [ok_response()])
    gate.policy.consent_waived = True  # the same engine object the service uses
    service.run_task("test_question_draft", draft_input(), actor=Actor(7))

    assert len(seen) == 1
    # No consent exists or is referenced; the record says none was required.
    assert fresh_db.rows("SELECT COUNT(*) FROM ai_consents") == [(0,)]
    assert fresh_db.rows("SELECT status, transmitted, consent_id, consent_required FROM ai_call_records") == [
        ("completed", "yes", None, 0)]
