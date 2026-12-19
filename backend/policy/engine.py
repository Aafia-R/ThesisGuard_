"""
The policy engine: may data of class X go to destination Y for purpose Z?

Rules, applied in this order in EVERY profile:
  0. The purpose must be a known purpose; "diagnostics" may only carry
     SYNTHETIC data (never personal or confidential student data).
  1. The destination must be in the catalog.
  2. The data class must be in the active profile's allow-list for that
     destination. (This is the ONLY thing a profile changes.)
  3. A real destination's privacy facts must be fresh (terms_checked within
     AI_TERMS_MAX_AGE_DAYS); stale facts are not trusted.
  4. PERSONAL and CONFIDENTIAL data sent to a *risky* destination needs
     consent specific to (user, destination, purpose, data class).
     A destination is risky if ANY of these is not known to be safe:
       trains_on_data, human_review, leaves_machine (true or "unknown"),
       retention (anything but "none", unless zero retention is ENABLED,
       not merely available), or a local endpoint that is required but not
       verified.
     The Decision carries the id of the EXACT consent record that allowed
     it, so the transmission record can reference that same consent.

A refusal is final: the engine never suggests or switches to another
destination.
"""

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Literal

from backend.policy.consent import ALL_PURPOSES, ConsentChecker, NoConsentRecorded
from backend.shared.ai_catalog import AICatalog, Destination
from backend.shared.data_classification import DataClass, is_synthetic

logger = logging.getLogger(__name__)

Outcome = Literal["allow", "deny", "consent_required"]


@dataclass(frozen=True)
class Decision:
    outcome: Outcome
    reason: str            # short machine-readable code, safe to log
    destination: str
    data_class: DataClass
    profile: str
    risks: tuple[str, ...] = ()
    # The consent record that authorised this decision (None if none was needed).
    consent_id: int | None = None

    @property
    def allowed(self) -> bool:
        return self.outcome == "allow"


def destination_risks(destination: Destination, endpoint_verified_local: bool) -> tuple[str, ...]:
    """Every reason this destination is not known to be private."""
    risks = []
    if destination.trains_on_data is not False:
        risks.append("may_train_on_data")
    if destination.human_review is not False:
        risks.append("may_human_review")
    if destination.leaves_machine is not False:
        risks.append("leaves_machine")
    if destination.retention != "none" and not destination.zero_data_retention_enabled:
        risks.append("may_retain_data")
    if destination.requires_verified_local_endpoint and not endpoint_verified_local:
        risks.append("local_endpoint_not_verified")
    return tuple(risks)


@dataclass
class PolicyEngine:
    catalog: AICatalog
    profile: str
    consent: ConsentChecker = field(default_factory=NoConsentRecorded)
    terms_max_age_days: int = 90
    # Destinations whose endpoint has been verified to be local. CP5 has no
    # adapters, so this is always empty in production: "local" Ollama is
    # treated as risky until CP6 verifies its endpoint.
    verified_local_destinations: frozenset[str] = frozenset()
    today: date | None = None
    # True when the server does not require per-user consent (REQUIRE_AI_CONSENT=false):
    # sends the profile allows are allowed without a consent record ("consent_waived").
    # Profile allow-lists, terms freshness and the diagnostics rule still apply.
    consent_waived: bool = False

    def __post_init__(self):
        if self.profile not in self.catalog.profiles:
            raise ValueError(f"unknown data policy profile: {self.profile!r}")

    def _today(self) -> date:
        # UTC, like every other date in ThesisGuard (audit L9).
        return self.today or datetime.now(timezone.utc).date()

    def terms_are_fresh(self, destination: Destination) -> bool:
        if destination.kind == "test":
            return True
        return (
            destination.terms_checked is not None
            and self._today() - destination.terms_checked <= timedelta(days=self.terms_max_age_days)
        )

    def authorize(self, *, destination: str, data_class: DataClass,
                  purpose: str, user_id: int, consent: ConsentChecker | None = None,
                  at: datetime | None = None) -> Decision:
        """
        `consent` overrides the engine's checker for this one decision: the
        final pre-transmission check passes a checker bound to its own
        database transaction, so the consent it finds is the one recorded.
        """
        def decide(outcome, reason, risks=(), consent_id=None):
            return Decision(outcome, reason, destination, data_class, self.profile,
                            tuple(risks), consent_id)

        if purpose not in ALL_PURPOSES:
            return decide("deny", "unknown_purpose")
        if purpose == "diagnostics" and not is_synthetic(data_class):
            return decide("deny", "diagnostics_synthetic_only")

        facts = self.catalog.destinations.get(destination)
        if facts is None:
            return decide("deny", "unknown_destination")

        allowed = self.catalog.profiles[self.profile].get(destination, frozenset())
        if data_class not in allowed:
            return decide("deny", "class_not_allowed_in_profile")

        if not self.terms_are_fresh(facts):
            return decide("deny", "privacy_facts_outdated")

        risks = destination_risks(facts, destination in self.verified_local_destinations)
        if data_class >= DataClass.PERSONAL and risks:
            if self.consent_waived:
                return decide("allow", "consent_waived", risks)
            grant = (consent or self.consent).find_grant(
                user_id=user_id, destination=destination,
                purpose=purpose, data_class=data_class, at=at,
            )
            if grant is None:
                return decide("consent_required", "consent_missing", risks)
            return decide("allow", "consented", risks, grant.id)

        return decide("allow", "allowed", risks)

    def relaxations(self) -> dict[str, list[str]]:
        """Destinations (and classes) this profile allows beyond 'default'."""
        default = self.catalog.profiles["default"]
        current = self.catalog.profiles[self.profile]
        extra = {}
        for destination, classes in current.items():
            added = classes - default.get(destination, frozenset())
            if added:
                extra[destination] = sorted(c.label for c in added)
        return extra

    def startup_warnings(self) -> list[str]:
        warnings = []
        relaxed = self.relaxations()
        if relaxed:
            details = "; ".join(f"{d}: {', '.join(c)}" for d, c in sorted(relaxed.items()))
            warnings.append(
                f"DATA POLICY PROFILE '{self.profile}' IS ACTIVE. It allows data beyond the "
                f"privacy-first default ({details}). Free-tier providers may train on and "
                "human-review submitted content; this is NOT private processing. " + (
                    "Per-user consent is OFF (REQUIRE_AI_CONSENT=false): allowed data is sent "
                    "without asking." if self.consent_waived else
                    "Personal and confidential data still require destination-specific consent.")
            )
        return warnings
