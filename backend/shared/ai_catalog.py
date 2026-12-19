"""
Loads and strictly validates config/ai.toml: destinations (dated privacy
facts), models (capabilities) and data-policy profiles (allow-lists).

Strictness is deliberate: an unknown key, a misspelt fact or a missing date
is an error, because a silently ignored privacy fact could make the policy
engine allow something it should not.
"""

import tomllib
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

from backend.shared.data_classification import DataClass

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "config" / "ai.toml"

TriState = bool | Literal["unknown"]

DESTINATION_KINDS = {"test", "ai_provider", "research_source"}
RETENTION_VALUES = {"none", "limited", "unknown"}
STRUCTURED_OUTPUT_MODES = {"json_schema_strict", "json_schema", "json_object", "none"}
ADAPTERS = {"fake", "demo", "openai_compatible"}
AUTH_MODES = {"bearer", "none"}
MAX_TOKENS_FIELDS = {"max_tokens", "max_completion_tokens"}
RATE_LIMIT_HEADER_DIALECTS = {"groq", "none"}
CAPABILITY_SOURCES = {"test", "documentation", "estimate", "live_verified"}
# Extra request fields a model entry may set. Anything else is rejected, so the
# catalog cannot smuggle tools or arbitrary parameters into requests.
ALLOWED_REQUEST_OPTIONS = {"reasoning_effort"}
REASONING_EFFORTS = {"none", "minimal", "low", "medium", "high"}

_PROVIDER_KEYS = {
    "adapter", "base_url", "base_url_env", "default_base_url", "api_key_env", "auth",
    "max_tokens_field", "retry_safe_statuses", "rate_limit_headers", "docs_url", "docs_checked",
}
_RATE_LIMIT_KEYS = {"rpm", "tpm", "rpd", "tpd", "daily_reset", "daily_reset_tz", "source", "checked"}
# How a provider's DAILY quota (rpd/tpd) resets. See README "Daily quota windows".
#   utc_midnight       resets at 00:00 UTC: enforced with exact UTC-day buckets
#   rolling_24h        a true rolling 24-hour window: enforced as one
#   provider_calendar  midnight in daily_reset_tz (e.g. Pacific time): enforced
#                      with a conservative rolling 25-hour window, which covers
#                      23/24/25-hour calendar days around daylight-saving changes
#   unknown            window not documented: the same 25-hour window, but only
#                      as ThesisGuard's own ceiling, never as a provider guarantee
DAILY_RESET_MODES = {"utc_midnight", "rolling_24h", "provider_calendar", "unknown"}

_DESTINATION_KEYS = {
    "kind", "provider", "plan", "description",
    "trains_on_data", "human_review", "retention",
    "zero_data_retention_available", "zero_data_retention_enabled",
    "leaves_machine", "requires_verified_local_endpoint",
    "terms_url", "terms_checked", "facts_note",
}
_TRISTATE_KEYS = {"trains_on_data", "human_review", "leaves_machine"}
_BOOL_KEYS = {
    "zero_data_retention_available", "zero_data_retention_enabled",
    "requires_verified_local_endpoint",
}
_MODEL_KEYS = {
    "destination", "provider_model", "context_window_tokens", "max_output_tokens",
    "structured_output", "reports_usage", "supports_seed", "supports_system_role",
    "supports_temperature", "timeout_seconds", "capability_source", "capability_checked",
    "capability_note", "request_options", "rate_limits",
}
_OPTIONAL_MODEL_KEYS = {"max_request_tokens"}


class CatalogError(ValueError):
    """config/ai.toml is invalid. The message names the offending entry."""


@dataclass(frozen=True)
class Destination:
    key: str
    kind: str
    provider: str
    plan: str
    description: str
    trains_on_data: TriState
    human_review: TriState
    retention: str
    zero_data_retention_available: bool
    zero_data_retention_enabled: bool
    leaves_machine: TriState
    requires_verified_local_endpoint: bool
    terms_url: str
    terms_checked: date | None
    facts_note: str


@dataclass(frozen=True)
class ProviderConfig:
    """How to reach a provider. Holds variable NAMES, never secret values."""

    key: str
    adapter: str
    base_url: str
    base_url_env: str
    default_base_url: str
    api_key_env: str
    auth: str
    max_tokens_field: str
    retry_safe_statuses: frozenset[int]
    rate_limit_headers: str
    docs_url: str
    docs_checked: str


RateValue = int | Literal["unknown"]


@dataclass(frozen=True)
class RateLimits:
    """Plan throughput and daily budgets. "unknown" = no advance throttling."""

    rpm: RateValue
    tpm: RateValue
    rpd: RateValue
    tpd: RateValue
    source: str
    checked: str
    daily_reset: str = "unknown"
    daily_reset_tz: str = ""


@dataclass(frozen=True)
class ModelSpec:
    """Capabilities of one model at one destination. Unknown = unsupported."""

    key: str
    destination: str
    provider_model: str
    context_window_tokens: int
    max_output_tokens: int
    structured_output: str
    reports_usage: bool
    supports_seed: bool
    supports_system_role: bool
    supports_temperature: bool
    timeout_seconds: int
    capability_source: str
    capability_checked: str
    capability_note: str
    request_options: dict
    rate_limits: RateLimits
    max_request_tokens: int | None = None

    @property
    def capabilities_verified(self) -> bool:
        return self.capability_source in ("test", "live_verified")


@dataclass(frozen=True)
class AICatalog:
    destinations: dict[str, Destination]
    models: dict[str, ModelSpec]
    profiles: dict[str, dict[str, frozenset[DataClass]]]
    providers: dict[str, ProviderConfig]


def _require_exact_keys(entry: dict, allowed: set[str], where: str) -> None:
    unknown = set(entry) - allowed
    missing = allowed - set(entry)
    if unknown:
        raise CatalogError(f"{where}: unknown key(s) {sorted(unknown)}")
    if missing:
        raise CatalogError(f"{where}: missing key(s) {sorted(missing)}")


def _tristate(value, where: str) -> TriState:
    if value is True or value is False or value == "unknown":
        return value
    raise CatalogError(f"{where}: must be true, false or \"unknown\", got {value!r}")


def _parse_destination(key: str, entry: dict) -> Destination:
    where = f"destinations.{key}"
    _require_exact_keys(entry, _DESTINATION_KEYS, where)

    for name in _TRISTATE_KEYS:
        _tristate(entry[name], f"{where}.{name}")
    for name in _BOOL_KEYS:
        if not isinstance(entry[name], bool):
            raise CatalogError(f"{where}.{name}: must be true or false")

    if entry["kind"] not in DESTINATION_KINDS:
        raise CatalogError(f"{where}.kind: must be one of {sorted(DESTINATION_KINDS)}")
    if entry["retention"] not in RETENTION_VALUES:
        raise CatalogError(f"{where}.retention: must be one of {sorted(RETENTION_VALUES)}")
    if entry["zero_data_retention_enabled"] and not entry["zero_data_retention_available"]:
        raise CatalogError(
            f"{where}: zero_data_retention_enabled cannot be true when the "
            "provider does not offer zero data retention"
        )

    terms_checked = None
    if entry["kind"] != "test":
        if not entry["terms_url"]:
            raise CatalogError(f"{where}.terms_url: required for real destinations")
        try:
            terms_checked = date.fromisoformat(entry["terms_checked"])
        except (TypeError, ValueError):
            raise CatalogError(
                f"{where}.terms_checked: required as YYYY-MM-DD for real destinations"
            ) from None

    return Destination(
        key=key,
        kind=entry["kind"],
        provider=entry["provider"],
        plan=entry["plan"],
        description=entry["description"],
        trains_on_data=entry["trains_on_data"],
        human_review=entry["human_review"],
        retention=entry["retention"],
        zero_data_retention_available=entry["zero_data_retention_available"],
        zero_data_retention_enabled=entry["zero_data_retention_enabled"],
        leaves_machine=entry["leaves_machine"],
        requires_verified_local_endpoint=entry["requires_verified_local_endpoint"],
        terms_url=entry["terms_url"],
        terms_checked=terms_checked,
        facts_note=entry["facts_note"],
    )


def _positive_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _parse_provider(key: str, entry: dict) -> ProviderConfig:
    where = f"providers.{key}"
    _require_exact_keys(entry, _PROVIDER_KEYS, where)

    if entry["adapter"] not in ADAPTERS:
        raise CatalogError(f"{where}.adapter: must be one of {sorted(ADAPTERS)}")
    if entry["auth"] not in AUTH_MODES:
        raise CatalogError(f"{where}.auth: must be one of {sorted(AUTH_MODES)}")
    if entry["max_tokens_field"] not in MAX_TOKENS_FIELDS:
        raise CatalogError(f"{where}.max_tokens_field: must be one of {sorted(MAX_TOKENS_FIELDS)}")
    if entry["rate_limit_headers"] not in RATE_LIMIT_HEADER_DIALECTS:
        raise CatalogError(f"{where}.rate_limit_headers: must be one of {sorted(RATE_LIMIT_HEADER_DIALECTS)}")
    statuses = entry["retry_safe_statuses"]
    if not isinstance(statuses, list) or not all(_positive_int(s) and 400 <= s <= 599 for s in statuses):
        raise CatalogError(f"{where}.retry_safe_statuses: must be a list of HTTP error statuses")
    if entry["auth"] == "bearer" and not entry["api_key_env"]:
        raise CatalogError(f"{where}.api_key_env: required when auth is 'bearer'")
    if entry["adapter"] == "openai_compatible" and not (
        entry["base_url"] or entry["base_url_env"] or entry["default_base_url"]
    ):
        raise CatalogError(f"{where}: a base_url, base_url_env or default_base_url is required")

    return ProviderConfig(key=key, **{**entry, "retry_safe_statuses": frozenset(statuses)})


def _parse_rate_limits(raw, where: str) -> RateLimits:
    if not isinstance(raw, dict):
        raise CatalogError(f"{where}: must be a table")
    _require_exact_keys(raw, _RATE_LIMIT_KEYS, where)
    for name in ("rpm", "tpm", "rpd", "tpd"):
        if not (raw[name] == "unknown" or _positive_int(raw[name])):
            raise CatalogError(f"{where}.{name}: must be a positive integer or \"unknown\"")
    if raw["daily_reset"] not in DAILY_RESET_MODES:
        raise CatalogError(f"{where}.daily_reset: must be one of {sorted(DAILY_RESET_MODES)}")
    if not isinstance(raw["daily_reset_tz"], str):
        raise CatalogError(f"{where}.daily_reset_tz: must be a string")
    if raw["daily_reset"] == "provider_calendar":
        if not raw["daily_reset_tz"] or "/" not in raw["daily_reset_tz"]:
            raise CatalogError(f"{where}.daily_reset_tz: provider_calendar needs a time zone name, e.g. \"America/Los_Angeles\"")
    elif raw["daily_reset_tz"]:
        raise CatalogError(f"{where}.daily_reset_tz: only allowed with daily_reset = \"provider_calendar\"")
    return RateLimits(**raw)


def _parse_model(key: str, entry: dict, destinations: dict) -> ModelSpec:
    where = f"models.{key}"
    unknown = set(entry) - _MODEL_KEYS - _OPTIONAL_MODEL_KEYS
    missing = _MODEL_KEYS - set(entry)
    if unknown:
        raise CatalogError(f"{where}: unknown key(s) {sorted(unknown)}")
    if missing:
        raise CatalogError(f"{where}: missing key(s) {sorted(missing)}")

    if entry["destination"] not in destinations:
        raise CatalogError(f"{where}.destination: unknown destination {entry['destination']!r}")
    if entry["structured_output"] not in STRUCTURED_OUTPUT_MODES:
        raise CatalogError(f"{where}.structured_output: must be one of {sorted(STRUCTURED_OUTPUT_MODES)}")
    for name in ("context_window_tokens", "max_output_tokens", "timeout_seconds"):
        if not _positive_int(entry[name]):
            raise CatalogError(f"{where}.{name}: must be a positive integer")
    if "max_request_tokens" in entry and not _positive_int(entry["max_request_tokens"]):
        raise CatalogError(f"{where}.max_request_tokens: must be a positive integer")
    for name in ("reports_usage", "supports_seed", "supports_system_role", "supports_temperature"):
        if not isinstance(entry[name], bool):
            raise CatalogError(f"{where}.{name}: must be true or false")
    if entry["capability_source"] not in CAPABILITY_SOURCES:
        raise CatalogError(f"{where}.capability_source: must be one of {sorted(CAPABILITY_SOURCES)}")

    options = entry["request_options"]
    if not isinstance(options, dict) or set(options) - ALLOWED_REQUEST_OPTIONS:
        raise CatalogError(
            f"{where}.request_options: only {sorted(ALLOWED_REQUEST_OPTIONS)} are allowed"
        )
    if "reasoning_effort" in options and options["reasoning_effort"] not in REASONING_EFFORTS:
        raise CatalogError(f"{where}.request_options.reasoning_effort: must be one of {sorted(REASONING_EFFORTS)}")

    return ModelSpec(
        key=key,
        **{**entry, "request_options": dict(options),
           "rate_limits": _parse_rate_limits(entry["rate_limits"], f"{where}.rate_limits")},
    )


def _parse_profiles(raw: dict, destinations: dict) -> dict:
    if "default" not in raw:
        raise CatalogError("profiles: a 'default' profile is required")

    profiles = {}
    for name, allow_lists in raw.items():
        parsed = {}
        for destination, labels in allow_lists.items():
            if destination not in destinations:
                raise CatalogError(f"profiles.{name}: unknown destination {destination!r}")
            if not isinstance(labels, list):
                raise CatalogError(f"profiles.{name}.{destination}: must be a list of data classes")
            try:
                parsed[destination] = frozenset(DataClass.from_label(label) for label in labels)
            except ValueError as error:
                raise CatalogError(f"profiles.{name}.{destination}: {error}") from None
        profiles[name] = parsed
    return profiles


def parse_catalog(data: dict) -> AICatalog:
    allowed_top = {"schema_version", "providers", "destinations", "models", "profiles"}
    unknown = set(data) - allowed_top
    if unknown:
        raise CatalogError(f"unknown top-level key(s) {sorted(unknown)}")
    if data.get("schema_version") != 1:
        raise CatalogError("schema_version must be 1")

    providers = {
        key: _parse_provider(key, entry)
        for key, entry in data.get("providers", {}).items()
    }
    destinations = {
        key: _parse_destination(key, entry)
        for key, entry in data.get("destinations", {}).items()
    }
    for destination in destinations.values():
        if destination.provider not in providers:
            raise CatalogError(
                f"destinations.{destination.key}.provider: unknown provider {destination.provider!r}"
            )
    models = {
        key: _parse_model(key, entry, destinations)
        for key, entry in data.get("models", {}).items()
    }
    profiles = _parse_profiles(data.get("profiles", {}), destinations)

    return AICatalog(destinations=destinations, models=models, profiles=profiles, providers=providers)


def load_catalog(path: Path | str = DEFAULT_CATALOG_PATH) -> AICatalog:
    path = Path(path)
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except FileNotFoundError:
        raise CatalogError(f"AI catalog not found: {path}") from None
    except tomllib.TOMLDecodeError as error:
        raise CatalogError(f"AI catalog is not valid TOML: {error}") from None
    return parse_catalog(data)
