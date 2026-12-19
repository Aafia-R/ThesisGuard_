"""API schemas for /ai: destinations, consents, usage and transmission history."""

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

TriStateValue = bool | Literal["unknown"]


class PrivacyFacts(BaseModel):
    trains_on_data: TriStateValue
    human_review: TriStateValue
    retention: str
    zero_data_retention_available: bool
    zero_data_retention_enabled: bool
    leaves_machine: TriStateValue
    requires_verified_local_endpoint: bool


class ConsentOption(BaseModel):
    """One (purpose, data class) a student may consent to for a destination."""

    purpose: str
    data_class: str
    allowed_by_profile: bool          # the active data policy permits this class here
    consent_required: bool            # sending this class here needs consent
    consent_status: Literal["none", "active", "no_longer_valid"]
    consent_id: int | None
    text: str                         # the exact wording the student agrees to


class DestinationView(BaseModel):
    key: str
    provider: str
    plan: str
    description: str
    facts: PrivacyFacts
    terms_url: str
    terms_checked: date | None
    terms_fresh: bool
    facts_note: str
    facts_fingerprint: str
    consent_text_version: int
    options: list[ConsentOption]


class ConsentCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    destination: str = Field(min_length=1, max_length=60)
    purpose: Literal["thesis_analysis", "viva_preparation"]
    data_class: Literal["personal", "confidential"]
    # You can only consent to the facts and wording you were shown.
    acknowledged_terms_checked: date
    acknowledged_text_version: int = Field(ge=1)


class ConsentView(BaseModel):
    id: int
    destination: str
    purpose: str
    data_class: str
    terms_checked: date
    terms_url: str
    consent_text_version: int
    granted_at: datetime
    expires_at: datetime
    ended_at: datetime | None
    end_reason: str | None
    # Computed now: active (valid), no_longer_valid (stale/expired, not yet
    # marked), or ended.
    status: Literal["active", "no_longer_valid", "ended"]
    no_longer_valid_reason: str | None


class RevocationResponse(BaseModel):
    consent: ConsentView
    notice: str


class ModelLimitView(BaseModel):
    model: str
    requests_per_day: int | None
    tokens_per_day: int | None
    # exact_utc | rolling_24h | provider_calendar_conservative | local_ceiling_unknown_window
    window: str
    limit_reached: bool


class UsageView(BaseModel):
    day: date
    resets_at: datetime                 # next midnight UTC
    requests_used: int
    tokens_used: int
    request_limit: int
    token_limit: int
    service_limit_reached: bool         # ThesisGuard-wide ceiling (no global numbers shown)
    model_limits: list[ModelLimitView]


class TransmissionView(BaseModel):
    """Metadata only: never content, prompts or answers."""

    id: int
    request_id: str
    created_at: datetime
    completed_at: datetime | None
    task: str
    purpose: str
    destination: str
    destination_plan: str
    model: str
    data_class: str
    attempt_no: int
    attempt_kind: str
    consent_id: int | None
    status: str
    transmitted: str | None
    outcome: str | None
    charged_requests: int | None
    charged_tokens: int | None
    terms_checked: date | None
    terms_url: str | None
    fields_sent: dict


class TransmissionPage(BaseModel):
    items: list[TransmissionView]
    next_before_id: int | None
