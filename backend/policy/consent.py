"""
Consent interface, purposes, and the destination-facts fingerprint.

Consent is always specific to ALL of: the user, the destination (provider
and plan), the purpose, and the data class. Consent for one combination
never implies another.

A consent is also tied to WHAT the student was shown: the destination's
terms date and a fingerprint of its privacy facts at the time of granting,
plus the version of ThesisGuard's consent wording. If any of these changes,
the old consent stops being valid automatically.

Implementations:
  * NoConsentRecorded            never grants (the safe default; tests)
  * DatabaseConsentChecker       real, revocable records
                                 (backend/modules/ai_governance/consents.py)
"""

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from backend.shared.ai_catalog import Destination
from backend.shared.data_classification import DataClass

# Purposes a STUDENT may consent to. Anything else is refused by the API and
# by a database CHECK on ai_consents.purpose.
STUDENT_PURPOSES = ("thesis_analysis", "viva_preparation")
# Internal purposes. "diagnostics" may only ever carry SYNTHETIC data (policy
# rule in every profile + a CHECK on ai_call_records). Widening this scope
# requires separate approval.
INTERNAL_PURPOSES = ("diagnostics",)
ALL_PURPOSES = STUDENT_PURPOSES + INTERNAL_PURPOSES

# Classes a student can consent to. Lower classes never need consent.
CONSENTABLE_CLASSES = (DataClass.PERSONAL, DataClass.CONFIDENTIAL)

# Bump whenever the consent wording shown to students changes: every
# existing consent then becomes stale and must be granted again.
CONSENT_TEXT_VERSION = 1
CONSENT_TEXT = (
    "I agree that ThesisGuard may send the selected kind of my data ({data_class}) "
    "to {provider} ({plan}) for {purpose}. I have read the privacy facts recorded for "
    "this destination on {terms_checked}. Free-tier providers may store, review or "
    "train on what they receive. I can revoke this consent at any time; revoking "
    "stops future sending, but data that was already sent cannot be recalled by "
    "ThesisGuard and remains subject to the provider's own terms."
)

REVOCATION_NOTICE = (
    "Consent revoked. ThesisGuard will not send further data under this consent. "
    "Data that was already sent cannot be recalled by ThesisGuard; it remains "
    "subject to the provider's own retention terms (recorded in your transmission history)."
)


def facts_fingerprint(destination: Destination) -> str:
    """
    SHA-256 of the destination's privacy facts in a fixed order. A change to
    any fact is detected even if terms_checked was not updated.
    """
    facts = {
        "key": destination.key,
        "provider": destination.provider,
        "plan": destination.plan,
        "trains_on_data": destination.trains_on_data,
        "human_review": destination.human_review,
        "retention": destination.retention,
        "zero_data_retention_available": destination.zero_data_retention_available,
        "zero_data_retention_enabled": destination.zero_data_retention_enabled,
        "leaves_machine": destination.leaves_machine,
        "requires_verified_local_endpoint": destination.requires_verified_local_endpoint,
        "terms_url": destination.terms_url,
        "terms_checked": destination.terms_checked.isoformat() if destination.terms_checked else None,
    }
    canonical = json.dumps(facts, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ConsentGrant:
    """The exact consent record that authorises a transmission."""

    id: int | None
    terms_checked: str | None = None
    facts_fingerprint: str | None = None


class ConsentChecker(Protocol):
    def find_grant(
        self,
        *,
        user_id: int,
        destination: str,
        purpose: str,
        data_class: DataClass,
        at: datetime | None = None,
    ) -> ConsentGrant | None: ...


class NoConsentRecorded:
    """The safe default: no consent exists, so consent-required sends are denied."""

    def find_grant(self, *, user_id: int, destination: str, purpose: str,
                   data_class: DataClass, at: datetime | None = None) -> ConsentGrant | None:
        return None
