"""
AIService.run_task: the single path from a ThesisGuard service to a model.

    1  AI enabled?                         -> AI_DISABLED
    2  task registered and enabled?        -> AI_TASK_NOT_CONFIGURED
    3  input is the task's input model     -> AI_INPUT_INVALID
    4  effective data class = strictest classified input
    5  resolve model: task override, else global default (catalog key)
    6  model capabilities fit the task     -> AI_CAPABILITY_MISMATCH
    7  POLICY (destination, class, purpose, user) -> DATA_POLICY_*  (nothing sent)
       This early check fails fast; it does NOT authorise any transmission.
    8  assemble prompt (untrusted-data envelope) and check the context budget
    9  attempts, all on the SAME model: initial, up to 2 retries for temporary
       errors, then at most 1 repair if the output is invalid. EACH attempt:
         a. per-minute spacing (in-process limiter; may wait or refuse)
         b. usage gate authorize_attempt(): the authorisation boundary. In
            production this is transaction T1 (final policy + consent check,
            daily-limit reservation, call record). Refusal sends nothing.
         c. the provider call
         d. usage gate complete_attempt(): records the outcome exactly once
   10  validate output strictly             -> AI_INVALID_OUTPUT
   11  mechanical grounding                 -> AI_GROUNDING_FAILED / dropped items
   12  result with provenance

Every decision and every provider attempt is recorded as metadata only
(backend.policy.transmission). There is no fallback to another provider or
model under any circumstances.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel

from backend.ai import context_budget, errors
from backend.ai.grounding import GroundingReport, ground_output
from backend.ai.prompts import build_messages, collect, estimate_tokens
from backend.ai.rate_limits import RateLimiter, refuse_if_wait_too_long
from backend.ai.registry import ProviderRegistry
from backend.ai.schema_dialects import to_provider_schema
from backend.ai.tasks import TASKS, TaskRegistry, TaskSpec
from backend.ai.timeouts import required_stale_after_minutes
from backend.ai.types import AIMessage, AIRequest, AIResponse
from backend.ai.usage_gate import AttemptContext, Reservation, UsageGate, reservation_estimate
from backend.ai.validation import OutputValidationFailure, repair_instruction, validate_output
from backend.policy import transmission
from backend.policy.engine import PolicyEngine
from backend.shared.ai_catalog import AICatalog, ModelSpec

logger = logging.getLogger(__name__)

MAX_RETRIES = 2
MAX_REPAIRS = 1
CONTEXT_SAFETY_MARGIN = context_budget.CONTEXT_SAFETY_MARGIN    # one definition (context_budget.py)


@dataclass(frozen=True)
class Actor:
    """Who the task runs for. Used for policy/consent; never logged raw."""

    user_id: int


@dataclass(frozen=True)
class AIConfig:
    enabled: bool = False
    default_model: str | None = None
    task_models: dict | None = None
    pseudonym_key: str | None = None
    # AI_CALL_STALE_AFTER_MINUTES: must cover the longest possible attempt
    # (backend/ai/timeouts.py), checked before every task run.
    call_stale_after_minutes: int = 60

    @classmethod
    def from_settings(cls, settings) -> "AIConfig":
        return cls(
            enabled=settings.ai_enabled,
            default_model=settings.ai_default_model,
            task_models=dict(settings.ai_task_models),
            pseudonym_key=settings.log_pseudonym_key,
            call_stale_after_minutes=settings.ai_call_stale_after_minutes,
        )


@dataclass(frozen=True)
class Provenance:
    request_id: str
    task: str
    task_version: int
    model_key: str
    destination: str
    provider_model: str
    data_class: str
    attempts: int
    repairs: int
    input_tokens: int | None
    output_tokens: int | None


@dataclass(frozen=True)
class TaskResult:
    output: BaseModel
    grounding: GroundingReport
    provenance: Provenance
    # Internal mapping from prompt labels back to ids (never sent or logged).
    document_labels: dict
    work_labels: dict


class AIService:
    def __init__(self, *, config: AIConfig, catalog: AICatalog, policy: PolicyEngine,
                 usage: UsageGate,
                 providers: ProviderRegistry | None = None, tasks: TaskRegistry = TASKS,
                 sleep: Callable[[float], None] = time.sleep,
                 rate_limiter: RateLimiter | None = None):
        self.config = config
        self.catalog = catalog
        self.policy = policy
        self.usage = usage
        self.providers = providers or ProviderRegistry(catalog)
        self.tasks = tasks
        self.sleep = sleep
        self.rate_limiter = rate_limiter or RateLimiter()

    # --- resolution ---------------------------------------------------------

    def resolve_model(self, task_name: str) -> ModelSpec:
        key = (self.config.task_models or {}).get(task_name) or self.config.default_model
        if not key:
            raise errors.AITaskNotConfiguredError(f"no model configured for task {task_name!r}")
        model = self.catalog.models.get(key)
        if model is None:
            raise errors.AITaskNotConfiguredError(f"model {key!r} is not in the AI catalog")
        return model

    @staticmethod
    def read_timeout(spec: TaskSpec, model: ModelSpec) -> float:
        return float(max(spec.timeout_seconds, model.timeout_seconds))

    def check_stale_threshold(self, spec: TaskSpec, model: ModelSpec) -> None:
        """
        Refuse (before anything is sent) to start an attempt that could still
        be running when recovery would treat its record as abandoned.
        """
        required = required_stale_after_minutes(self.read_timeout(spec, model))
        if self.config.call_stale_after_minutes < required:
            raise errors.AITaskNotConfiguredError(
                f"AI_CALL_STALE_AFTER_MINUTES={self.config.call_stale_after_minutes} is below the "
                f"{required} minutes one attempt of {spec.name} on {model.key} may take"
            )

    @staticmethod
    def check_capabilities(spec: TaskSpec, model: ModelSpec) -> None:
        if spec.needs_structured_output and model.structured_output == "none":
            raise errors.AICapabilityMismatchError(f"{model.key} has no structured output")
        if spec.max_output_tokens > model.max_output_tokens:
            raise errors.AICapabilityMismatchError(f"{model.key} max output is too small")

    # --- context window (backend/ai/context_budget.py) ---------------------------

    @staticmethod
    def _messages(spec: TaskSpec, task_input: BaseModel, collected, model: ModelSpec) -> list[AIMessage]:
        system, user = build_messages(spec, task_input, collected)
        if not model.supports_system_role:
            # Same content, one message: for models without a system role.
            return [AIMessage("user", f"{system.content}\n\n{user.content}")]
        return [system, user]

    def fits_context(self, task_name: str, task_input: BaseModel) -> context_budget.ContextFit:
        """
        Would this input fit the configured model's context? Builds the exact
        initial prompt (no policy check, no request, nothing recorded), so a
        caller such as the analysis runner can shrink its input until it fits.
        """
        spec = self.tasks.get(task_name)
        model = self.resolve_model(spec.name)
        messages = self._messages(spec, task_input, collect(task_input), model)
        return context_budget.fit(messages, model, spec.max_output_tokens)

    @staticmethod
    def _require_fit(messages, spec: TaskSpec, model: ModelSpec, kind: str) -> None:
        result = context_budget.fit(messages, model, spec.max_output_tokens)
        if not result.fits:
            raise errors.AIContextTooLongError(       # nothing was sent: before any provider request
                f"{kind} prompt: estimated {result.estimated_tokens} tokens, limit {result.limit_tokens}",
                transmitted="no")

    @staticmethod
    def _check_reported_context(response: AIResponse, messages, spec: TaskSpec, model: ModelSpec,
                                destination) -> None:
        # Only for real destinations: the in-process test provider reports
        # placeholder usage numbers, which say nothing about a real prompt.
        if destination.kind == "test":
            return
        problem = context_budget.reported_context_problem(
            response.usage.input_tokens, context_budget.estimate_input_tokens(messages), model,
            spec.max_output_tokens)
        if problem:
            raise errors.AIContextOverflowSuspectedError(problem)

    # --- the pipeline -----------------------------------------------------------

    def run_task(self, task_name: str, task_input: BaseModel, *, actor: Actor) -> TaskResult:
        if not self.config.enabled:
            raise errors.AIDisabledError()

        spec = self.tasks.get(task_name)
        if not isinstance(task_input, spec.input_model):
            raise errors.AIInputInvalidError(f"expected {spec.input_model.__name__}")

        collected = collect(task_input)
        data_class = collected.data_class
        model = self.resolve_model(spec.name)
        self.check_capabilities(spec, model)
        self.check_stale_threshold(spec, model)
        destination = self.catalog.destinations[model.destination]

        request_id = transmission.new_request_id()
        subject = transmission.subject_ref(actor.user_id, self.config.pseudonym_key)
        common = dict(
            request_id=request_id, subject_ref=subject, task=spec.name,
            destination=destination.key, data_class=data_class.label,
        )

        decision = self.policy.authorize(
            destination=destination.key, data_class=data_class,
            purpose=spec.purpose, user_id=actor.user_id,
        )
        transmission.emit(
            "policy_decision", **common, purpose=spec.purpose, profile=decision.profile,
            decision=decision.outcome, reason=decision.reason, risks=list(decision.risks),
            stage="initial",
        )
        if decision.outcome == "deny":
            raise errors.DataPolicyDeniedError(decision.reason)
        if decision.outcome == "consent_required":
            raise errors.DataPolicyConsentRequiredError(decision.reason)

        messages = self._messages(spec, task_input, collected, model)

        # Context window, PRE-REQUEST (backend/ai/context_budget.py): checked
        # here for the initial request and again before every repair request,
        # always before the usage reservation and any provider request.
        self._require_fit(messages, spec, model, "initial")

        provider = self.providers.get(destination.provider)
        state = {"attempts": 0, "repairs": 0, "input_tokens": None, "output_tokens": None}
        fields_sent = collected.fields_sent()
        base = dict(request_id=request_id, user_id=actor.user_id, task=spec.name,
                    task_version=spec.version, purpose=spec.purpose, data_class=data_class,
                    model=model, destination=destination, fields_sent=fields_sent)
        response_format = model.structured_output if spec.needs_structured_output else "none"
        provider_schema = to_provider_schema(spec.output_model, response_format)

        def request_for(current_messages) -> AIRequest:
            return AIRequest(
                model=model.provider_model,
                messages=tuple(current_messages),
                max_output_tokens=spec.max_output_tokens,
                temperature=spec.temperature if model.supports_temperature else None,
                timeout_seconds=self.read_timeout(spec, model),
                response_format=response_format,
                json_schema=provider_schema,
                options=dict(model.request_options),
            )

        outcome = "error"
        report: GroundingReport | None = None
        try:
            response = self._call_with_retries(
                provider, request_for(messages), spec, model, common, base, state, "initial"
            )
            self._check_reported_context(response, messages, spec, model, destination)
            while True:
                try:
                    output = validate_output(response.text, spec.output_model)
                    break
                except OutputValidationFailure as failure:
                    if state["repairs"] >= MAX_REPAIRS:
                        raise errors.AIInvalidOutputError("output invalid after repair") from None
                    state["repairs"] += 1
                    messages = messages + [
                        AIMessage("assistant", response.text),
                        AIMessage("user", repair_instruction(failure.errors)),
                    ]
                    self._require_fit(messages, spec, model, "repair")
                    response = self._call_with_retries(
                        provider, request_for(messages), spec, model, common, base, state, "repair"
                    )
                    self._check_reported_context(response, messages, spec, model, destination)

            report = ground_output(output, collected, spec.guardrails)
            outcome = "ok"
        except errors.AIError as error:
            outcome = error.code.lower()
            raise
        finally:
            transmission.emit(
                "ai_task_result", **common, task_version=spec.version, model=model.key,
                outcome=outcome, attempts=state["attempts"], repairs=state["repairs"],
                items_dropped=report.items_dropped if report else None,
                quotes_located=report.quotes_located if report else None,
                semantic_support=report.semantic_support if report else None,
            )

        return TaskResult(
            output=output,
            grounding=report,
            provenance=Provenance(
                request_id=request_id, task=spec.name, task_version=spec.version,
                model_key=model.key, destination=destination.key,
                provider_model=model.provider_model, data_class=data_class.label,
                attempts=state["attempts"], repairs=state["repairs"],
                input_tokens=state["input_tokens"], output_tokens=state["output_tokens"],
            ),
            document_labels=dict(collected.document_labels),
            work_labels=dict(collected.work_labels),
        )

    # --- provider attempts ---------------------------------------------------------

    def _call_with_retries(self, provider, request: AIRequest, spec: TaskSpec, model: ModelSpec,
                           common: dict, base: dict, state: dict, kind: str) -> AIResponse:
        """
        Retries ONLY failures that are certainly not processed (error.retry_safe):
        the request never left this machine, or the provider's documented
        rejection (429 with Retry-After, or a status in retry_safe_statuses).
        Read/write timeouts and ambiguous 5xx are never retried, so a request
        is never generated (or charged) twice by us.
        """
        retries = 0
        estimated = estimate_tokens(request.messages) + request.max_output_tokens
        while True:
            # Our own limiter decides BEFORE sending; refusing sends nothing.
            wait = self.rate_limiter.plan(model.key, model.rate_limits, estimated)
            refuse_if_wait_too_long(wait, spec.max_retry_wait_seconds)
            if wait > 0:
                self.sleep(wait)
            authorized = self._authorize(request, common, base, state, kind if retries == 0 else "retry")
            try:
                return self._attempt(provider, request, model, common, base["fields_sent"], state,
                                     authorized, estimated)
            except errors.AIError as error:
                if not error.retry_safe or retries >= MAX_RETRIES:
                    raise
                if isinstance(error, errors.ProviderRateLimitError):
                    if error.retry_after is None or error.retry_after > spec.max_retry_wait_seconds:
                        raise
                    wait = error.retry_after
                else:
                    wait = min(2.0 ** retries, 8.0)
                retries += 1
                self.sleep(wait)

    def _authorize(self, request: AIRequest, common: dict, base: dict, state: dict,
                   kind: str) -> tuple[AttemptContext, Reservation]:
        """
        The authorisation boundary of ONE attempt (retries and repairs
        included). If the final check refuses (e.g. consent was revoked while
        this request waited), nothing is sent and nothing stays reserved.
        """
        reserved_input, reserved_output = reservation_estimate(request.messages, request.max_output_tokens)
        context = AttemptContext(
            **base, attempt_no=state["attempts"] + 1, attempt_kind=kind,
            reserved_input_tokens=reserved_input, reserved_output_tokens=reserved_output,
        )
        try:
            reservation = self.usage.authorize_attempt(context)
        except (errors.DataPolicyDeniedError, errors.DataPolicyConsentRequiredError) as error:
            transmission.emit(
                "policy_decision", **common, purpose=context.purpose,
                decision="deny" if isinstance(error, errors.DataPolicyDeniedError) else "consent_required",
                reason=error.detail, stage="final",
            )
            raise
        except errors.AIError:
            raise
        except Exception as error:
            # Fail closed: if usage cannot be recorded, nothing is sent.
            logger.error("AI authorisation transaction failed (%s); nothing was sent.", type(error).__name__)
            raise errors.AIUsageRecordingError(type(error).__name__) from None
        return context, reservation

    def _attempt(self, provider, request: AIRequest, model: ModelSpec, common: dict,
                 fields_sent: dict, state: dict, authorized: tuple[AttemptContext, Reservation],
                 estimated: int) -> AIResponse:
        """One provider call. Always recorded, even if it fails or times out."""
        context, reservation = authorized
        state["attempts"] = context.attempt_no
        attempt_no, kind = context.attempt_no, context.attempt_kind
        started = time.perf_counter()
        transmitted, outcome, usage = "assumed", "error", None
        documented_rejection = False

        try:
            try:
                response = provider.generate(request)
            except errors.AIError as error:
                transmitted = error.transmitted
                outcome = error.code.lower()
                # The provider answered with a rejection its documentation
                # guarantees was not processed: refunded, not charged.
                documented_rejection = error.retry_safe and transmitted == "yes"
                if transmitted == "no" or isinstance(error, (errors.ProviderRateLimitError,
                                                              errors.ProviderQuotaExhaustedError)):
                    self.rate_limiter.observe(model.key, error.rate_limits)
                else:
                    self.rate_limiter.record(model.key, estimated, error.rate_limits)
                raise
            except Exception as error:
                # A bug or unexpected failure inside an adapter: data may have
                # left, so record it as assumed-transmitted and fail safely.
                outcome = "unexpected_provider_error"
                self.rate_limiter.record(model.key, estimated)
                logger.error("Unexpected provider failure (%s).", type(error).__name__)
                raise errors.ProviderUnavailableError("unexpected provider failure",
                                                      transmitted="assumed") from error

            transmitted = "yes"
            usage = response.usage
            used = (usage.input_tokens or 0) + (usage.output_tokens or 0)
            self.rate_limiter.record(model.key, used or estimated, response.rate_limits)

            if response.tool_calls:
                outcome = "tool_call_rejected"
                raise errors.AIInvalidOutputError("provider returned tool calls; tools are never offered")
            if response.finish_reason == "content_filter":
                outcome = "content_blocked"
                raise errors.ProviderContentBlockedError()
            if response.finish_reason == "length":
                # Cut off at the output limit: a repair would be cut off too.
                outcome = "output_truncated"
                raise errors.AIOutputTruncatedError("finish_reason=length")
            outcome = "ok"
            for key in ("input_tokens", "output_tokens"):
                value = getattr(usage, key)
                if value is not None:
                    state[key] = (state[key] or 0) + value
            return response
        finally:
            duration_ms = int((time.perf_counter() - started) * 1000)
            self._complete(reservation, context, transmitted=transmitted, outcome=outcome,
                           documented_rejection=documented_rejection,
                           input_tokens=usage.input_tokens if usage else None,
                           output_tokens=usage.output_tokens if usage else None,
                           duration_ms=duration_ms)
            transmission.emit(
                "ai_attempt", **common, model=model.key, attempt_no=attempt_no,
                attempt_kind=kind, transmitted=transmitted, outcome=outcome,
                duration_ms=duration_ms,
                input_tokens=usage.input_tokens if usage else None,
                output_tokens=usage.output_tokens if usage else None,
                fields_sent=fields_sent,
            )

    def _complete(self, reservation: Reservation, context: AttemptContext, **outcome) -> None:
        """
        Record the attempt's outcome. A failure here never hides the
        provider's result: the reservation simply stays charged in full and
        maintenance later completes the record as abandoned.
        """
        try:
            if not self.usage.complete_attempt(reservation, context, **outcome):
                logger.warning("AI call record was already completed; nothing changed.")
        except Exception as error:
            logger.error("Could not record the AI call outcome (%s); the reservation stays charged.",
                         type(error).__name__)
