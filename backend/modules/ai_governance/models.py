"""
Database tables for AI consent, usage records, usage counters and
maintenance (Checkpoint 6b).

The database itself enforces as much as it can (CHECK constraints and, in
the migration, triggers), so a programming mistake cannot store an invalid
or misleading record:

  * SQLite stores text in INTEGER columns if asked to ("abc" passes
    "n >= 0" because text sorts after numbers). Every number and boolean
    column therefore also checks typeof(...) = 'integer'.
  * Dates are checked for format (GLOB) AND for being a real calendar day:
    SQLite's date() turns 2026-02-30 into 2026-03-02, so date(x) IS x only
    holds for real dates.
  * The CHECKs below are repeated, frozen, in the migration
    (migrations/versions/f1c6b8e2a4d7_*). A test checks that both define
    exactly the same constraint names.

Triggers (defined only in the migration, tested in test_ai_governance_schema.py):
  trg_ai_consents_immutable              scope/provenance never change;
                                         ended_at/end_reason set once only
  trg_ai_call_records_insert             records start as 'authorized', and
                                         carry a consent_id when consent was required
  trg_ai_call_records_provenance         identity/provenance never change; the
                                         two foreign keys may only become NULL
  trg_ai_call_records_completed          a completed record is frozen, except
                                         user_id/consent_id becoming NULL
                                         (account deletion), alone or together
"""

from datetime import date, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Date,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.database.base import Base
from backend.database.checks import is_int, lower_hex, nullable_int, real_date
from backend.database.types import UTCDateTime


CONSENT_END_REASONS = ("revoked", "expired", "terms_changed", "facts_changed", "text_changed")


class AIConsent(Base):
    __tablename__ = "ai_consents"
    __table_args__ = (
        CheckConstraint("purpose IN ('thesis_analysis','viva_preparation')", name="ck_ai_consents_purpose"),
        CheckConstraint("data_class IN ('personal','confidential')", name="ck_ai_consents_data_class"),
        CheckConstraint(real_date("terms_checked"), name="ck_ai_consents_terms_checked"),
        CheckConstraint(lower_hex("facts_fingerprint", 64), name="ck_ai_consents_fingerprint"),
        CheckConstraint(f"{is_int('consent_text_version')} AND consent_text_version >= 1",
                        name="ck_ai_consents_text_version"),
        CheckConstraint(f"{is_int('user_id')}", name="ck_ai_consents_user_id"),
        CheckConstraint("end_reason IS NULL OR end_reason IN "
                        "('revoked','expired','terms_changed','facts_changed','text_changed')",
                        name="ck_ai_consents_end_reason"),
        CheckConstraint("(ended_at IS NULL) = (end_reason IS NULL)", name="ck_ai_consents_end_pair"),
        CheckConstraint("expires_at > granted_at", name="ck_ai_consents_expiry_after_grant"),
        CheckConstraint("ended_at IS NULL OR ended_at >= granted_at", name="ck_ai_consents_end_after_grant"),
        CheckConstraint("end_reason IS NOT 'expired' OR ended_at = expires_at",
                        name="ck_ai_consents_expired_at_expiry"),
        Index("uq_ai_consents_active", "user_id", "destination", "purpose", "data_class",
              unique=True, sqlite_where=text("ended_at IS NULL")),
        Index("ix_ai_consents_user_id_id", "user_id", "id"),
        Index("ix_ai_consents_ended_at", "ended_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    destination: Mapped[str] = mapped_column(String(60), nullable=False)
    purpose: Mapped[str] = mapped_column(String(40), nullable=False)
    data_class: Mapped[str] = mapped_column(String(20), nullable=False)
    terms_checked: Mapped[date] = mapped_column(Date, nullable=False)
    terms_url: Mapped[str] = mapped_column(String(300), nullable=False)
    facts_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    consent_text_version: Mapped[int] = mapped_column(Integer, nullable=False)
    granted_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    ended_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    end_reason: Mapped[str | None] = mapped_column(String(20), nullable=True)


class AICallRecord(Base):
    """
    One row per ACTUAL provider attempt (initial, retry or repair). Metadata
    only: never prompts, thesis text, quotes, answers, output, keys, email
    addresses or document ids.

    Lifecycle: inserted as 'authorized' by the authorisation transaction (T1)
    immediately before sending; changed exactly once to 'completed' by
    complete_call_record(); then frozen.
    """

    __tablename__ = "ai_call_records"
    __table_args__ = (
        UniqueConstraint("request_id", "attempt_no", name="uq_ai_call_records_request_attempt"),
        CheckConstraint(lower_hex("request_id", 32), name="ck_acr_request_id"),
        CheckConstraint(lower_hex("facts_fingerprint", 64), name="ck_acr_fingerprint"),
        CheckConstraint(f"{is_int('attempt_no')} AND attempt_no >= 1", name="ck_acr_attempt_no"),
        CheckConstraint("attempt_kind IN ('initial','retry','repair') "
                        "AND ((attempt_kind = 'initial') = (attempt_no = 1))", name="ck_acr_attempt_kind"),
        CheckConstraint(f"user_id IS NULL OR {is_int('user_id')}", name="ck_acr_user_id"),
        CheckConstraint(f"consent_id IS NULL OR {is_int('consent_id')}", name="ck_acr_consent_id"),
        CheckConstraint(f"{is_int('consent_required')} AND consent_required IN (0,1)",
                        name="ck_acr_consent_required"),
        CheckConstraint(f"{is_int('task_version')} AND task_version >= 1", name="ck_acr_task_version"),
        CheckConstraint("purpose IN ('thesis_analysis','viva_preparation','diagnostics')", name="ck_acr_purpose"),
        CheckConstraint("data_class IN ('synthetic','public_verified','personal','confidential')",
                        name="ck_acr_data_class"),
        CheckConstraint("purpose <> 'diagnostics' OR data_class = 'synthetic'", name="ck_acr_diagnostics"),
        CheckConstraint(f"terms_checked IS NULL OR ({real_date('terms_checked')})", name="ck_acr_terms_date"),
        CheckConstraint("(terms_checked IS NULL) = (terms_url IS NULL)", name="ck_acr_terms_pair"),
        CheckConstraint(f"{real_date('usage_day')} AND usage_day = substr(created_at, 1, 10)",
                        name="ck_acr_usage_day"),
        CheckConstraint("json_valid(fields_sent) AND json_type(fields_sent) = 'object'",
                        name="ck_acr_fields_sent"),
        CheckConstraint(f"{is_int('reserved_input_tokens')} AND reserved_input_tokens >= 0",
                        name="ck_acr_reserved_in"),
        CheckConstraint(f"{is_int('reserved_output_tokens')} AND reserved_output_tokens >= 1",
                        name="ck_acr_reserved_out"),
        CheckConstraint(nullable_int("charged_requests", "charged_requests IN (0,1)"), name="ck_acr_charged_req"),
        CheckConstraint(nullable_int("charged_tokens", "charged_tokens >= 0"), name="ck_acr_charged_tok"),
        CheckConstraint(nullable_int("input_tokens", "input_tokens >= 0"), name="ck_acr_input_tok"),
        CheckConstraint(nullable_int("output_tokens", "output_tokens >= 0"), name="ck_acr_output_tok"),
        CheckConstraint(nullable_int("duration_ms", "duration_ms >= 0"), name="ck_acr_duration"),
        CheckConstraint("status IN ('authorized','completed')", name="ck_acr_status"),
        CheckConstraint("transmitted IS NULL OR transmitted IN ('no','yes','assumed')", name="ck_acr_transmitted"),
        CheckConstraint("outcome IS NULL OR (length(outcome) BETWEEN 1 AND 40 AND outcome GLOB '[a-z]*' "
                        "AND outcome NOT GLOB '*[^a-z0-9_]*')", name="ck_acr_outcome"),
        CheckConstraint("status <> 'authorized' OR (transmitted IS NULL AND outcome IS NULL "
                        "AND completed_at IS NULL AND charged_requests IS NULL AND charged_tokens IS NULL "
                        "AND input_tokens IS NULL AND output_tokens IS NULL AND duration_ms IS NULL)",
                        name="ck_acr_authorized_shape"),
        CheckConstraint("status <> 'completed' OR (transmitted IS NOT NULL AND outcome IS NOT NULL "
                        "AND completed_at IS NOT NULL AND charged_requests IS NOT NULL "
                        "AND charged_tokens IS NOT NULL AND completed_at >= created_at)",
                        name="ck_acr_completed_shape"),
        CheckConstraint("charged_requests IS NOT 0 OR charged_tokens = 0", name="ck_acr_zero_request_zero_tokens"),
        CheckConstraint("transmitted IS NOT 'no' OR charged_requests = 0", name="ck_acr_not_sent_free"),
        CheckConstraint("transmitted IS NOT 'assumed' OR (charged_requests = 1 AND "
                        "charged_tokens = reserved_input_tokens + reserved_output_tokens)",
                        name="ck_acr_assumed_full"),
        CheckConstraint("outcome IS NOT 'abandoned' OR transmitted = 'assumed'", name="ck_acr_abandoned_assumed"),
        Index("ix_ai_call_records_user_id_id", "user_id", "id"),
        Index("ix_ai_call_records_model_key_created_at", "model_key", "created_at"),
        Index("ix_ai_call_records_created_at", "created_at"),
        Index("ix_ai_call_records_status_created_at", "status", "created_at"),
        # AUTOINCREMENT: ids are never reused, which keeps keyset pagination
        # of the transmission history stable.
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    request_id: Mapped[str] = mapped_column(String(32), nullable=False)
    attempt_no: Mapped[int] = mapped_column(Integer, nullable=False)
    attempt_kind: Mapped[str] = mapped_column(String(10), nullable=False)
    user_id: Mapped[int | None] = mapped_column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    consent_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("ai_consents.id", ondelete="SET NULL"), nullable=True
    )
    consent_required: Mapped[bool] = mapped_column(Boolean, nullable=False)
    task: Mapped[str] = mapped_column(String(60), nullable=False)
    task_version: Mapped[int] = mapped_column(Integer, nullable=False)
    purpose: Mapped[str] = mapped_column(String(40), nullable=False)
    data_class: Mapped[str] = mapped_column(String(20), nullable=False)
    profile: Mapped[str] = mapped_column(String(30), nullable=False)
    destination: Mapped[str] = mapped_column(String(60), nullable=False)
    destination_plan: Mapped[str] = mapped_column(String(30), nullable=False)
    model_key: Mapped[str] = mapped_column(String(100), nullable=False)
    provider_model: Mapped[str] = mapped_column(String(100), nullable=False)
    terms_checked: Mapped[date | None] = mapped_column(Date, nullable=True)
    terms_url: Mapped[str | None] = mapped_column(String(300), nullable=True)
    facts_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(12), nullable=False)
    transmitted: Mapped[str | None] = mapped_column(String(8), nullable=True)
    outcome: Mapped[str | None] = mapped_column(String(40), nullable=True)
    usage_day: Mapped[date] = mapped_column(Date, nullable=False)
    reserved_input_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    reserved_output_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    charged_requests: Mapped[int | None] = mapped_column(Integer, nullable=True)
    charged_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fields_sent: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)


_COUNTER_CHECKS = (
    ("requests", f"{is_int('requests')} AND requests >= 0"),
    ("tokens", f"{is_int('tokens')} AND tokens >= 0"),
    ("day", real_date("day")),
)


class AIUsageUserCounter(Base):
    """Per-user usage for one UTC day. Deleted with the user (CASCADE)."""

    __tablename__ = "ai_usage_user_counters"
    __table_args__ = (
        CheckConstraint(is_int("user_id"), name="ck_ai_usage_user_counters_user_id"),
        *(CheckConstraint(sql, name=f"ck_ai_usage_user_counters_{name}") for name, sql in _COUNTER_CHECKS),
    )

    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), primary_key=True, nullable=False
    )
    day: Mapped[date] = mapped_column(Date, primary_key=True, nullable=False)
    requests: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    tokens: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")


class AIUsageSharedCounter(Base):
    """Service-wide usage for one UTC day (scope 'global' only)."""

    __tablename__ = "ai_usage_shared_counters"
    __table_args__ = (
        CheckConstraint("scope = 'global'", name="ck_ai_usage_shared_counters_scope"),
        CheckConstraint("subject = ''", name="ck_ai_usage_shared_counters_subject"),
        *(CheckConstraint(sql, name=f"ck_ai_usage_shared_counters_{name}") for name, sql in _COUNTER_CHECKS),
    )

    scope: Mapped[str] = mapped_column(String(10), primary_key=True, nullable=False)
    subject: Mapped[str] = mapped_column(String(100), primary_key=True, nullable=False, server_default="")
    day: Mapped[date] = mapped_column(Date, primary_key=True, nullable=False)
    requests: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    tokens: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")


class MaintenanceRun(Base):
    """
    A single row ('ai_retention') coordinating the periodic clean-up across
    threads and processes: a run must claim a lease with a fresh owner token,
    and every batch re-checks that token inside its own write transaction.
    """

    __tablename__ = "maintenance_runs"
    __table_args__ = (
        CheckConstraint("name = 'ai_retention'", name="ck_maintenance_runs_name"),
        CheckConstraint(f"owner_token IS NULL OR ({lower_hex('owner_token', 32)})",
                        name="ck_maintenance_runs_owner_token"),
        CheckConstraint("(owner_token IS NULL) = (lease_until IS NULL)", name="ck_maintenance_runs_lease_pair"),
    )

    name: Mapped[str] = mapped_column(String(40), primary_key=True)
    owner_token: Mapped[str | None] = mapped_column(String(32), nullable=True)
    lease_until: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    last_started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    last_finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
