"""
Read models for the /ai endpoints. Everything here is scoped to the
current user; nothing reveals other users' data or global usage numbers.
"""

from datetime import datetime, time, timedelta, timezone
from functools import lru_cache

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.modules.ai_governance.consents import invalid_reason
from backend.modules.ai_governance.models import AICallRecord, AIConsent
from backend.modules.ai_governance.schemas import (
    ConsentOption,
    ConsentView,
    DestinationView,
    ModelLimitView,
    PrivacyFacts,
    TransmissionPage,
    TransmissionView,
    UsageView,
)
from backend.modules.ai_governance.usage import (
    WINDOW_LABELS,
    global_today,
    model_window_usage,
    usage_today,
)
from backend.policy.consent import (
    CONSENT_TEXT,
    CONSENT_TEXT_VERSION,
    CONSENTABLE_CLASSES,
    STUDENT_PURPOSES,
    facts_fingerprint,
)
from backend.policy.engine import PolicyEngine, destination_risks
from backend.shared.ai_catalog import AICatalog, load_catalog
from backend.shared.data_classification import DataClass

PURPOSE_LABELS = {"thesis_analysis": "analysing your thesis", "viva_preparation": "viva preparation"}


@lru_cache(maxsize=1)
def get_ai_catalog() -> AICatalog:
    return load_catalog()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def consent_view(consent: AIConsent, catalog: AICatalog, now: datetime) -> ConsentView:
    if consent.ended_at is not None:
        status, reason = "ended", None
    else:
        reason = invalid_reason(consent, catalog.destinations.get(consent.destination), now)
        status = "active" if reason is None else "no_longer_valid"
    return ConsentView(
        id=consent.id, destination=consent.destination, purpose=consent.purpose,
        data_class=consent.data_class, terms_checked=consent.terms_checked, terms_url=consent.terms_url,
        consent_text_version=consent.consent_text_version, granted_at=consent.granted_at,
        expires_at=consent.expires_at, ended_at=consent.ended_at, end_reason=consent.end_reason,
        status=status, no_longer_valid_reason=reason,
    )


def consent_text(destination, purpose: str, data_class: DataClass) -> str:
    return CONSENT_TEXT.format(
        data_class=data_class.label, provider=destination.provider, plan=destination.plan,
        purpose=PURPOSE_LABELS[purpose],
        terms_checked=destination.terms_checked.isoformat() if destination.terms_checked else "never",
    )


def list_destinations(session: Session, catalog: AICatalog, policy: PolicyEngine,
                      user_id: int, now: datetime) -> list[DestinationView]:
    """
    Real destinations only (never the test fake). consent_required assumes a
    "local" destination's endpoint is verified loopback: startup refuses to
    use one that is not (backend/ai/setup.py), so that is the only way it
    can ever receive data.
    """
    active = {
        (c.destination, c.purpose, c.data_class): c
        for c in session.scalars(
            select(AIConsent).where(AIConsent.user_id == user_id, AIConsent.ended_at.is_(None))
        )
    }
    allowed = catalog.profiles[policy.profile]
    views = []
    for destination in catalog.destinations.values():
        if destination.kind == "test":
            continue
        risks = destination_risks(destination, endpoint_verified_local=True)
        options = []
        for purpose in STUDENT_PURPOSES:
            for data_class in CONSENTABLE_CLASSES:
                consent = active.get((destination.key, purpose, data_class.label))
                if consent is None:
                    status = "none"
                elif invalid_reason(consent, destination, now) is None:
                    status = "active"
                else:
                    status = "no_longer_valid"
                options.append(ConsentOption(
                    purpose=purpose, data_class=data_class.label,
                    allowed_by_profile=data_class in allowed.get(destination.key, frozenset()),
                    consent_required=bool(risks), consent_status=status,
                    consent_id=consent.id if consent is not None and status == "active" else None,
                    text=consent_text(destination, purpose, data_class),
                ))
        views.append(DestinationView(
            key=destination.key, provider=destination.provider, plan=destination.plan,
            description=destination.description,
            facts=PrivacyFacts(
                trains_on_data=destination.trains_on_data, human_review=destination.human_review,
                retention=destination.retention,
                zero_data_retention_available=destination.zero_data_retention_available,
                zero_data_retention_enabled=destination.zero_data_retention_enabled,
                leaves_machine=destination.leaves_machine,
                requires_verified_local_endpoint=destination.requires_verified_local_endpoint,
            ),
            terms_url=destination.terms_url, terms_checked=destination.terms_checked,
            terms_fresh=policy.terms_are_fresh(destination), facts_note=destination.facts_note,
            facts_fingerprint=facts_fingerprint(destination), consent_text_version=CONSENT_TEXT_VERSION,
            options=options,
        ))
    return views


def usage_view(session: Session, catalog: AICatalog, settings, user_id: int, now: datetime) -> UsageView:
    day = now.date()
    requests, tokens = usage_today(session, user_id, day)
    global_requests, global_tokens = global_today(session, day)
    configured = [settings.ai_default_model, *dict(settings.ai_task_models).values()]
    model_limits = []
    for key in dict.fromkeys(k for k in configured if k):
        model = catalog.models.get(key)
        if model is None:
            continue
        rpd = model.rate_limits.rpd if isinstance(model.rate_limits.rpd, int) else None
        tpd = model.rate_limits.tpd if isinstance(model.rate_limits.tpd, int) else None
        if rpd is None and tpd is None:
            continue
        used_requests, used_tokens = model_window_usage(session, model, now)
        model_limits.append(ModelLimitView(
            model=key, requests_per_day=rpd, tokens_per_day=tpd,
            window=WINDOW_LABELS[model.rate_limits.daily_reset],
            limit_reached=(rpd is not None and used_requests >= rpd)
                          or (tpd is not None and used_tokens >= tpd),
        ))
    return UsageView(
        day=day, resets_at=datetime.combine(day + timedelta(days=1), time(0), tzinfo=timezone.utc),
        requests_used=requests, tokens_used=tokens,
        request_limit=settings.ai_user_daily_request_limit, token_limit=settings.ai_user_daily_token_limit,
        service_limit_reached=(global_requests >= settings.ai_global_daily_request_limit
                               or global_tokens >= settings.ai_global_daily_token_limit),
        model_limits=model_limits,
    )


def transmission_page(session: Session, user_id: int, limit: int, before_id: int | None) -> TransmissionPage:
    """
    Keyset pagination, newest first: `WHERE user_id = :me AND id < :before_id
    ORDER BY id DESC`, served by the (user_id, id) index. Ids are never reused
    (AUTOINCREMENT) and retention only deletes the oldest rows, so paging is
    stable: no row appears twice and none is skipped.
    """
    query = select(AICallRecord).where(AICallRecord.user_id == user_id)
    if before_id is not None:
        query = query.where(AICallRecord.id < before_id)
    rows = list(session.scalars(query.order_by(AICallRecord.id.desc()).limit(limit + 1)))
    has_more = len(rows) > limit
    rows = rows[:limit]
    return TransmissionPage(
        items=[TransmissionView(
            id=r.id, request_id=r.request_id, created_at=r.created_at, completed_at=r.completed_at,
            task=r.task, purpose=r.purpose, destination=r.destination, destination_plan=r.destination_plan,
            model=r.model_key, data_class=r.data_class, attempt_no=r.attempt_no, attempt_kind=r.attempt_kind,
            consent_id=r.consent_id, status=r.status, transmitted=r.transmitted, outcome=r.outcome,
            charged_requests=r.charged_requests, charged_tokens=r.charged_tokens,
            terms_checked=r.terms_checked, terms_url=r.terms_url, fields_sent=r.fields_sent,
        ) for r in rows],
        next_before_id=rows[-1].id if has_more and rows else None,
    )
