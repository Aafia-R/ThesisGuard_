"""
Consent records: lookup (for the policy engine), grant, revoke, list, and
ending consents that have become stale.

A consent is VALID only while ALL of these hold (checked live, every time):
  * it has not ended (ended_at IS NULL);
  * now < expires_at (UTC; fixed when granted: granted_at + max age);
  * the destination's terms_checked still equals the one shown at grant time;
  * the destination's facts fingerprint still matches;
  * ThesisGuard's consent wording version is unchanged.

Validity never depends on the stale ones having been MARKED as ended; the
marking (end_stale_consents) only records when a consent stopped being
valid, for retention.
"""

from datetime import date, datetime, timedelta, timezone

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.database.connection import ImmediateSessionLocal, SessionLocal
from backend.modules.ai_governance.errors import (
    ConsentNotApplicableError,
    ConsentNotFoundError,
    ConsentTextChangedError,
    DestinationNotFoundError,
    TermsChangedError,
    TermsOutdatedError,
)
from backend.modules.ai_governance.models import AIConsent
from backend.policy.consent import (
    CONSENT_TEXT_VERSION,
    CONSENTABLE_CLASSES,
    STUDENT_PURPOSES,
    ConsentGrant,
    facts_fingerprint,
)
from backend.policy.engine import PolicyEngine
from backend.shared.ai_catalog import AICatalog, Destination
from backend.shared.data_classification import DataClass


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def invalid_reason(consent: AIConsent, destination: Destination | None, now: datetime) -> str | None:
    """None if the consent is valid now; otherwise the end_reason it gets."""
    if now >= consent.expires_at:
        return "expired"
    if destination is None:
        return "facts_changed"
    if destination.terms_checked != consent.terms_checked:
        return "terms_changed"
    if facts_fingerprint(destination) != consent.facts_fingerprint:
        return "facts_changed"
    if consent.consent_text_version != CONSENT_TEXT_VERSION:
        return "text_changed"
    return None


def end_time(consent: AIConsent, reason: str, now: datetime) -> datetime:
    """Expiry is recorded exactly; other staleness at first detection (>= the true time)."""
    return consent.expires_at if reason == "expired" else now


def _active(session: Session, user_id: int, destination: str, purpose: str, data_class: str):
    return session.scalar(
        select(AIConsent).where(
            AIConsent.user_id == user_id, AIConsent.destination == destination,
            AIConsent.purpose == purpose, AIConsent.data_class == data_class,
            AIConsent.ended_at.is_(None),
        )
    )


class DatabaseConsentChecker:
    """
    The policy engine's view of consent records.

    With `session`, the lookup runs inside that transaction: the final
    pre-transmission check passes T1's session, so the consent it finds is
    exactly the one written into the call record. Without, a short read
    session is used (the early, informational check).
    """

    def __init__(self, catalog: AICatalog, *, session: Session | None = None, session_factory=SessionLocal):
        self.catalog = catalog
        self.session = session
        self.session_factory = session_factory

    def find_grant(self, *, user_id: int, destination: str, purpose: str,
                   data_class: DataClass, at: datetime | None = None) -> ConsentGrant | None:
        now = at or utcnow()
        if self.session is not None:
            return self._find(self.session, user_id, destination, purpose, data_class, now)
        session = self.session_factory()
        try:
            return self._find(session, user_id, destination, purpose, data_class, now)
        finally:
            session.close()

    def _find(self, session, user_id, destination, purpose, data_class, now) -> ConsentGrant | None:
        consent = _active(session, user_id, destination, purpose, data_class.label)
        if consent is None:
            return None
        if invalid_reason(consent, self.catalog.destinations.get(destination), now) is not None:
            return None
        return ConsentGrant(consent.id, consent.terms_checked.isoformat(), consent.facts_fingerprint)


# --- Granting and revoking --------------------------------------------------------------


def grant_consent(*, catalog: AICatalog, policy: PolicyEngine, user_id: int, destination_key: str,
                  purpose: str, data_class: str, acknowledged_terms_checked: date,
                  acknowledged_text_version: int, max_age_days: int,
                  now: datetime | None = None, session_factory=ImmediateSessionLocal) -> tuple[AIConsent, bool]:
    """Returns (consent, created). Idempotent for an identical, currently valid consent."""
    now = now or utcnow()
    destination = catalog.destinations.get(destination_key)
    if destination is None or destination.kind == "test":
        raise DestinationNotFoundError()
    if purpose not in STUDENT_PURPOSES:
        raise ValueError("purpose")       # the API schema rejects these first (422)
    klass = DataClass.from_label(data_class)
    if klass not in CONSENTABLE_CLASSES:
        raise ValueError("data_class")
    if not policy.terms_are_fresh(destination):
        raise TermsOutdatedError()
    if acknowledged_terms_checked != destination.terms_checked:
        raise TermsChangedError(destination.terms_checked)
    if acknowledged_text_version != CONSENT_TEXT_VERSION:
        raise ConsentTextChangedError(CONSENT_TEXT_VERSION)
    if klass not in policy.catalog.profiles[policy.profile].get(destination_key, frozenset()):
        raise ConsentNotApplicableError()

    session = session_factory()
    try:
        try:
            with session.begin():
                existing = _active(session, user_id, destination_key, purpose, data_class)
                if existing is not None:
                    reason = invalid_reason(existing, destination, now)
                    if reason is None:
                        return existing, False
                    # End the stale row FIRST, then insert: the partial unique
                    # index (one active row per scope) is checked per statement.
                    session.execute(
                        update(AIConsent).where(AIConsent.id == existing.id, AIConsent.ended_at.is_(None))
                        .values(ended_at=end_time(existing, reason, now), end_reason=reason)
                    )
                consent = AIConsent(
                    user_id=user_id, destination=destination_key, purpose=purpose,
                    data_class=data_class, terms_checked=destination.terms_checked,
                    terms_url=destination.terms_url, facts_fingerprint=facts_fingerprint(destination),
                    consent_text_version=CONSENT_TEXT_VERSION, granted_at=now,
                    expires_at=now + timedelta(days=max_age_days),
                )
                session.add(consent)
                session.flush()
            return consent, True
        except IntegrityError:
            # A simultaneous identical grant won the race (BEGIN IMMEDIATE
            # makes this very unlikely; the unique index makes it harmless).
            session.rollback()
            with session.begin():
                existing = _active(session, user_id, destination_key, purpose, data_class)
                if existing is not None and invalid_reason(existing, destination, now) is None:
                    return existing, False
            raise
    finally:
        session.close()


def revoke_consent(*, user_id: int, consent_id: int, now: datetime | None = None,
                   session_factory=ImmediateSessionLocal) -> AIConsent:
    """Ends the consent now. Another user's consent is reported as not found."""
    now = now or utcnow()
    session = session_factory()
    try:
        with session.begin():
            consent = session.scalar(
                select(AIConsent).where(AIConsent.id == consent_id, AIConsent.user_id == user_id)
            )
            if consent is None:
                raise ConsentNotFoundError()
            if consent.ended_at is None:
                consent.ended_at = now
                consent.end_reason = "revoked"
        return consent
    finally:
        session.close()


def list_consents(session: Session, user_id: int) -> list[AIConsent]:
    return list(session.scalars(
        select(AIConsent).where(AIConsent.user_id == user_id).order_by(AIConsent.id.desc())
    ))


# --- Maintenance ----------------------------------------------------------------------


def end_stale_consents(session: Session, catalog: AICatalog, now: datetime,
                       after_id: int, limit: int) -> tuple[int, int | None]:
    """
    Examine up to `limit` active consents with id > after_id; end the ones
    no longer valid. Returns (number examined, last id examined).
    Keyset iteration, so valid consents are never re-examined in one run.
    """
    consents = list(session.scalars(
        select(AIConsent).where(AIConsent.ended_at.is_(None), AIConsent.id > after_id)
        .order_by(AIConsent.id).limit(limit)
    ))
    for consent in consents:
        reason = invalid_reason(consent, catalog.destinations.get(consent.destination), now)
        if reason is not None:
            consent.ended_at = end_time(consent, reason, now)
            consent.end_reason = reason
    session.flush()
    return len(consents), (consents[-1].id if consents else None)
