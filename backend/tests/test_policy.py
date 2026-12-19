"""
The data-policy gate. Profiles only change allow-lists; consent, "unknown is
unsafe", verified-local endpoints and fresh terms apply in every profile.
"""

import copy
import tomllib
from datetime import date

import pytest

from backend.policy.consent import NoConsentRecorded
from backend.policy.engine import PolicyEngine
from backend.shared.ai_catalog import DEFAULT_CATALOG_PATH, load_catalog, parse_catalog
from backend.shared.data_classification import DataClass
from backend.tests.ai_support import TODAY, GrantedConsent

ALL = list(DataClass)
C, P, S, PV = DataClass.CONFIDENTIAL, DataClass.PERSONAL, DataClass.SYNTHETIC, DataClass.PUBLIC_VERIFIED


def engine(profile="default", consent=None, verified=(), today=TODAY, catalog=None):
    return PolicyEngine(catalog=catalog or load_catalog(), profile=profile,
                        consent=consent or NoConsentRecorded(),
                        verified_local_destinations=frozenset(verified), today=today)


def decide(e, destination, data_class, user_id=1, purpose="viva_preparation"):
    return e.authorize(destination=destination, data_class=data_class, purpose=purpose, user_id=user_id)


# Expected outcome for every destination x class, in both profiles, with NO consent.
EXPECTED = {
    "default": {
        "fake":         {S: "allow", PV: "allow", P: "allow", C: "allow"},
        "ollama_local": {S: "allow", PV: "allow", P: "consent_required", C: "consent_required"},
        "gemini_free":  {S: "allow", PV: "allow", P: "deny", C: "deny"},
        "groq_free":    {S: "allow", PV: "allow", P: "deny", C: "deny"},
    },
    "fyp_demo": {
        "fake":         {S: "allow", PV: "allow", P: "allow", C: "allow"},
        "ollama_local": {S: "allow", PV: "allow", P: "consent_required", C: "consent_required"},
        "gemini_free":  {S: "allow", PV: "allow", P: "consent_required", C: "consent_required"},
        "groq_free":    {S: "allow", PV: "allow", P: "consent_required", C: "consent_required"},
    },
}


@pytest.mark.parametrize("profile", ["default", "fyp_demo"])
def test_every_destination_and_class(profile):
    e = engine(profile)
    for destination, outcomes in EXPECTED[profile].items():
        for data_class, expected in outcomes.items():
            assert decide(e, destination, data_class).outcome == expected, (profile, destination, data_class)


def test_default_profile_is_privacy_first_and_fyp_demo_must_be_explicit():
    from backend.config import Settings
    assert Settings(jwt_secret_key="x" * 32).data_policy_profile == "default"
    assert engine("default").startup_warnings() == []


def test_fyp_demo_warns_and_names_every_relaxation():
    warnings = engine("fyp_demo").startup_warnings()
    assert len(warnings) == 1
    assert "fyp_demo" in warnings[0] and "NOT private" in warnings[0]
    assert "gemini_free" in warnings[0] and "groq_free" in warnings[0]
    assert engine("fyp_demo").relaxations() == {
        "gemini_free": ["confidential", "personal"], "groq_free": ["confidential", "personal"],
    }


def test_fyp_demo_never_bypasses_consent():
    no_consent = decide(engine("fyp_demo"), "gemini_free", C)
    assert no_consent.outcome == "consent_required"
    assert {"may_train_on_data", "may_human_review", "leaves_machine"} <= set(no_consent.risks)


def test_consent_must_match_user_destination_purpose_and_class_exactly():
    grant = (12, "gemini_free", "viva_preparation", C)
    e = engine("fyp_demo", consent=GrantedConsent(grant))

    assert decide(e, "gemini_free", C, user_id=12).outcome == "allow"
    assert decide(e, "gemini_free", C, user_id=13).outcome == "consent_required"          # other user
    assert decide(e, "groq_free", C, user_id=12).outcome == "consent_required"            # other destination
    assert decide(e, "gemini_free", C, user_id=12, purpose="thesis_analysis").outcome == "consent_required"
    assert decide(e, "gemini_free", P, user_id=12).outcome == "consent_required"          # other class
    # Consent cannot override the profile: default still denies confidential to Gemini free.
    assert decide(engine("default", consent=GrantedConsent(grant)), "gemini_free", C, user_id=12).outcome == "deny"


def test_unknown_facts_are_never_treated_as_safe():
    decision = decide(engine("fyp_demo"), "groq_free", C)
    assert decision.outcome == "consent_required"
    assert {"may_train_on_data", "may_human_review", "may_retain_data"} <= set(decision.risks)


def _catalog_with(**groq_changes):
    with DEFAULT_CATALOG_PATH.open("rb") as file:
        data = copy.deepcopy(tomllib.load(file))
    data["destinations"]["groq_free"].update(groq_changes)
    return parse_catalog(data)


def test_zero_retention_available_is_not_the_same_as_enabled():
    available_only = decide(engine("fyp_demo", catalog=_catalog_with()), "groq_free", C)
    assert "may_retain_data" in available_only.risks

    enabled = decide(engine("fyp_demo", catalog=_catalog_with(zero_data_retention_enabled=True)), "groq_free", C)
    assert "may_retain_data" not in enabled.risks
    assert enabled.outcome == "consent_required"     # other unknowns still make it risky


def test_local_ollama_is_risky_until_its_endpoint_is_verified():
    unverified = decide(engine("default"), "ollama_local", C)
    assert unverified.outcome == "consent_required"
    assert unverified.risks == ("local_endpoint_not_verified",)

    verified = decide(engine("default", verified={"ollama_local"}), "ollama_local", C)
    assert verified.outcome == "allow" and verified.risks == ()


def test_outdated_privacy_facts_are_not_trusted():
    stale = engine("fyp_demo", today=date(2027, 6, 1))     # more than 90 days after 2026-11-22
    assert decide(stale, "gemini_free", S).outcome == "deny"
    assert decide(stale, "gemini_free", S).reason == "privacy_facts_outdated"
    assert decide(stale, "fake", C).outcome == "allow"      # test destination is exempt


def test_unknown_destination_and_profile():
    assert decide(engine(), "mystery_ai", S).reason == "unknown_destination"
    with pytest.raises(ValueError, match="unknown data policy profile"):
        engine("relaxed_everything")


def test_a_refusal_never_names_another_destination():
    decision = decide(engine("default"), "gemini_free", C)
    assert decision.destination == "gemini_free" and decision.outcome == "deny"
