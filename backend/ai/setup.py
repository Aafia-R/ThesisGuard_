"""
Wiring: build the AIService from settings, and validate AI configuration at
startup.

Two kinds of problem are kept apart:
  * CONFIGURATION errors stop startup when AI is enabled: an unknown model,
    a provider without an adapter, a missing API key for a provider that a
    configured model uses, a "local" destination whose endpoint is not
    loopback, stale privacy facts, an invalid catalog or profile, or an
    AI_CALL_STALE_AFTER_MINUTES shorter than one attempt may take
    (backend/ai/timeouts.py).
  * PROVIDER HEALTH is never checked at startup (no network access here).
    A provider outage surfaces as a normal error on the request that needs
    it; the rest of ThesisGuard keeps working.

With AI_ENABLED=false (the default) nothing here touches the catalog, the
policy profile, credentials or any provider.

build_ai_service() always wires the PERSISTENT pieces: consent records from
the database and the DatabaseUsageGate (authorisation transaction, call
records, daily limits). There is no production path without them.
"""

from collections.abc import Mapping

from backend.ai.credentials import (
    MissingCredentialError,
    credential_environment,
    is_loopback_url,
    resolve_api_key,
    resolve_base_url,
)
from backend.ai.registry import ProviderRegistry
from backend.ai.service import AIConfig, AIService
from backend.ai.tasks import TASKS, TaskRegistry, TaskSpec
from backend.ai.timeouts import recovery_stale_after_minutes, required_stale_after_minutes
from backend.policy.consent import ConsentChecker, NoConsentRecorded
from backend.policy.engine import PolicyEngine
from backend.shared.ai_catalog import AICatalog, CatalogError, load_catalog


class AIConfigurationError(RuntimeError):
    pass


def verified_local_destinations(catalog: AICatalog, environ: Mapping[str, str]) -> frozenset[str]:
    """Destinations that require a local endpoint AND whose endpoint is loopback."""
    verified = set()
    for destination in catalog.destinations.values():
        if not destination.requires_verified_local_endpoint:
            continue
        provider = catalog.providers[destination.provider]
        if is_loopback_url(resolve_base_url(provider, environ)):
            verified.add(destination.key)
    return frozenset(verified)


def build_policy_engine(settings, catalog: AICatalog, consent: ConsentChecker | None = None,
                        environ: Mapping[str, str] | None = None) -> PolicyEngine:
    return PolicyEngine(
        catalog=catalog,
        profile=settings.data_policy_profile,
        consent=consent or NoConsentRecorded(),
        terms_max_age_days=settings.ai_terms_max_age_days,
        verified_local_destinations=verified_local_destinations(catalog, environ or {}),
        consent_waived=not getattr(settings, "require_ai_consent", True),
    )


def build_ai_service(settings, *, catalog: AICatalog | None = None,
                     providers: ProviderRegistry | None = None,
                     consent: ConsentChecker | None = None,
                     environ: Mapping[str, str] | None = None,
                     session_factory=None) -> AIService:
    # Imported here: the governance module needs the database layer, which
    # the rest of backend.ai deliberately does not depend on.
    from backend.database.connection import ImmediateSessionLocal, SessionLocal
    from backend.modules.ai_governance.consents import DatabaseConsentChecker
    from backend.modules.ai_governance.usage import DailyLimits, DatabaseUsageGate

    catalog = catalog or load_catalog()
    environ = credential_environment() if environ is None else environ
    consent = consent or DatabaseConsentChecker(catalog, session_factory=SessionLocal)
    policy = build_policy_engine(settings, catalog, consent, environ)
    return AIService(
        config=AIConfig.from_settings(settings),
        catalog=catalog,
        policy=policy,
        usage=DatabaseUsageGate(policy=policy, catalog=catalog, limits=DailyLimits.from_settings(settings),
                                session_factory=session_factory or ImmediateSessionLocal),
        providers=providers or ProviderRegistry(catalog, environ=environ),
    )


DEFAULT_TASK_TIMEOUT = TaskSpec.__dataclass_fields__["timeout_seconds"].default


def all_task_timeouts(tasks: TaskRegistry = TASKS) -> list[float]:
    """Every registered task's timeout, plus the default for tasks yet to come."""
    return [DEFAULT_TASK_TIMEOUT, *(spec.timeout_seconds for spec in tasks.specs())]


def recovery_threshold_minutes(settings, catalog: AICatalog) -> int:
    """AI_CALL_STALE_AFTER_MINUTES, raised to the catalog-wide floor (see timeouts.py)."""
    return recovery_stale_after_minutes(settings.ai_call_stale_after_minutes, catalog, all_task_timeouts())


def _task_timeouts(tasks: TaskRegistry, configured_for: str) -> list[float]:
    """Timeouts of the tasks that may run on a configured model."""
    specs = {spec.name: spec for spec in tasks.specs()}
    if configured_for == "(default)":
        return [spec.timeout_seconds for spec in specs.values()] or [DEFAULT_TASK_TIMEOUT]
    spec = specs.get(configured_for)
    return [spec.timeout_seconds if spec else DEFAULT_TASK_TIMEOUT]


def check_ai_startup(settings, *, catalog: AICatalog | None = None,
                     providers: ProviderRegistry | None = None,
                     environ: Mapping[str, str] | None = None,
                     tasks: TaskRegistry = TASKS) -> list[str]:
    """Return warnings to log; raise AIConfigurationError if AI is misconfigured."""
    if not settings.ai_enabled:
        return []

    environ = credential_environment() if environ is None else environ
    try:
        catalog = catalog or load_catalog()
        engine = build_policy_engine(settings, catalog, environ=environ)
    except (CatalogError, ValueError) as error:
        raise AIConfigurationError(str(error)) from None

    providers = providers or ProviderRegistry(catalog, environ=environ)
    configured = {"(default)": settings.ai_default_model, **dict(settings.ai_task_models)}
    if not any(configured.values()):
        raise AIConfigurationError("AI_ENABLED is true but no AI_DEFAULT_MODEL or AI_TASK_MODELS is set")

    warnings = []
    for task, key in configured.items():
        if not key:
            continue
        model = catalog.models.get(key)
        if model is None:
            raise AIConfigurationError(f"{task}: model {key!r} is not in config/ai.toml")
        destination = catalog.destinations[model.destination]
        provider = catalog.providers[destination.provider]

        if not providers.has_adapter(destination.provider):
            raise AIConfigurationError(
                f"{task}: no adapter is implemented for provider {destination.provider!r}"
            )
        try:
            resolve_api_key(provider, environ)
        except MissingCredentialError:
            raise AIConfigurationError(
                f"{task}: provider {provider.key!r} needs the environment variable "
                f"{provider.api_key_env}, which is not set"
            ) from None
        if destination.requires_verified_local_endpoint and destination.key not in engine.verified_local_destinations:
            raise AIConfigurationError(
                f"{task}: destination {destination.key!r} requires a local endpoint, but "
                f"{provider.base_url_env or 'its base URL'} does not point to a loopback address. "
                "Configure a separate destination for a remote server."
            )
        if not engine.terms_are_fresh(destination):
            raise AIConfigurationError(
                f"{task}: privacy facts for {destination.key!r} are older than "
                f"{settings.ai_terms_max_age_days} days; re-read the provider's terms and update terms_checked"
            )
        read_timeout = max([model.timeout_seconds, *_task_timeouts(tasks, task)])
        required = required_stale_after_minutes(read_timeout)
        if settings.ai_call_stale_after_minutes < required:
            raise AIConfigurationError(
                f"{task}: AI_CALL_STALE_AFTER_MINUTES={settings.ai_call_stale_after_minutes} is too low. "
                f"One attempt on {model.key!r} (read timeout {read_timeout:g} s) may take up to "
                f"{required} minutes including recording its result; a shorter threshold could mark a "
                "call that is still running as abandoned."
            )
        if destination.requires_verified_local_endpoint and provider.key == "ollama":
            # The context is an Ollama SERVER setting that no request can change
            # or report; a smaller one cuts prompts undetectably (context_budget.py).
            warnings.append(
                f"AI model {model.key!r} ({task}): ThesisGuard assumes the Ollama server runs with "
                f"OLLAMA_CONTEXT_LENGTH={model.context_window_tokens}. This is not verified; a smaller "
                "server context would truncate prompts without any error."
            )
        if not model.capabilities_verified:
            warnings.append(
                f"AI model {model.key!r} ({task}): capabilities come from {model.capability_source} "
                f"(checked {model.capability_checked or 'never'}) and have NOT been verified by a live call."
            )

    return engine.startup_warnings() + warnings
