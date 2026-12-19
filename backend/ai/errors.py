"""
Normalised AI errors. They extend AppException, so the existing error
handler turns them into the standard {"error": {...}} response. Messages are
safe for students: no provider internals, prompts, content or keys.

Two attributes drive retries and transmission records:
  retry_safe   True ONLY when the request was certainly not processed:
               it never left this machine (connection failure), or the
               provider rejected it in a way its documentation guarantees
               (a rate limit, or a status listed in retry_safe_statuses).
               Anything that may already have been processed, e.g. a read
               or write timeout or an ambiguous 5xx, is never retried, to
               avoid duplicate generation and duplicate charges.
  transmitted  "no" (never left the machine), "yes" (the provider answered)
               or "assumed" (it may have arrived; we cannot know).
"""

from backend.shared.exceptions import AppException


class AIError(AppException):
    code = "AI_ERROR"
    status = 502
    message = "The AI service could not complete this request."
    default_retry_safe = False
    default_transmitted = "yes"

    def __init__(self, detail: str | None = None, *, retry_after: float | None = None,
                 retry_safe: bool | None = None, transmitted: str | None = None,
                 rate_limits=None):
        # `detail` is for server-side diagnostics only and is never shown to users.
        self.detail = detail
        self.retry_after = retry_after
        self.retry_safe = self.default_retry_safe if retry_safe is None else retry_safe
        self.transmitted = transmitted or self.default_transmitted
        self.rate_limits = rate_limits
        super().__init__(code=self.code, message=self.message, status_code=self.status)


class AIDisabledError(AIError):
    code, status = "AI_DISABLED", 503
    message = "AI features are disabled on this server."


class AITaskNotConfiguredError(AIError):
    code, status = "AI_TASK_NOT_CONFIGURED", 503
    message = "This AI feature is not configured on this server."


class AIInputInvalidError(AIError):
    code, status = "AI_INPUT_INVALID", 422
    message = "The data provided for this AI task is invalid."


class AICapabilityMismatchError(AIError):
    code, status = "AI_CAPABILITY_MISMATCH", 422
    message = "The configured AI model cannot perform this task."


class AIContextTooLongError(AIError):
    code, status = "AI_CONTEXT_TOO_LONG", 422
    message = "This request is too large for the configured AI model."


class AIContextOverflowSuspectedError(AIError):
    """The provider's reported prompt size suggests the prompt was cut or the estimate failed."""
    code, status = "AI_CONTEXT_OVERFLOW_SUSPECTED", 502
    message = "The AI model may not have received the whole request; its answer was not used."


class AIExceedsRateBudgetError(AIError):
    """The request alone needs more tokens than the plan allows per minute."""

    code, status = "AI_EXCEEDS_RATE_BUDGET", 422
    message = ("This request is larger than the AI plan's per-minute token budget. "
               "It must be split into smaller parts or use a plan with a larger budget.")


class DataPolicyDeniedError(AIError):
    code, status = "DATA_POLICY_DENIED", 403
    message = "The data policy does not allow this data to be sent to the configured AI provider."


class DataPolicyConsentRequiredError(AIError):
    code, status = "DATA_POLICY_CONSENT_REQUIRED", 403
    message = "Your consent is required before this data can be sent to the configured AI provider."


class AIInvalidOutputError(AIError):
    code, status = "AI_INVALID_OUTPUT", 502
    message = "The AI response could not be used."


class AIOutputTruncatedError(AIError):
    """The model hit its output limit; a repair would be truncated too."""

    code, status = "AI_OUTPUT_TRUNCATED", 502
    message = "The AI response was cut off before it was complete."


class AIGroundingFailedError(AIError):
    code, status = "AI_GROUNDING_FAILED", 422
    message = "The AI response did not reference the thesis correctly and was rejected."


class LocalRateLimitError(AIError):
    """Our own limiter refused: waiting would take too long. Nothing was sent."""

    code, status = "AI_RATE_LIMITED", 429
    message = "The AI provider's usage limit has been reached. Please try again later."
    default_transmitted = "no"


class AIUsageLimitError(AIError):
    """
    A persistent daily limit (per user, service-wide, or a provider's daily
    quota) would be exceeded. Checked in the authorisation transaction, so
    nothing was sent and nothing was reserved.
    """

    code, status = "AI_USAGE_LIMIT_REACHED", 429
    default_transmitted = "no"
    _MESSAGES = {
        "user": "You have reached your daily AI usage limit. It resets at midnight UTC.",
        "global": "ThesisGuard's daily AI usage limit has been reached. Please try again tomorrow.",
        "model": "The AI provider's daily quota has been reached. Please try again later.",
    }

    def __init__(self, scope: str, detail: str | None = None):
        self.scope = scope
        self.message = self._MESSAGES[scope]
        super().__init__(detail)
        self.details = {"scope": scope}


class AIUsageRecordingError(AIError):
    """The authorisation transaction could not be completed (e.g. database busy). Fails closed."""

    code, status = "AI_USAGE_UNAVAILABLE", 503
    message = "The AI service is temporarily unavailable. Please try again shortly."
    default_transmitted = "no"


# --- Raised by provider adapters -------------------------------------------


class ProviderConnectionError(AIError):
    """Could not connect at all: the request never left this machine."""

    code, status = "AI_PROVIDER_UNREACHABLE", 502
    message = "The AI provider could not be reached."
    default_retry_safe = True
    default_transmitted = "no"


class ProviderAuthError(AIError):
    code, status = "AI_PROVIDER_ERROR", 502


class ProviderBadRequestError(AIError):
    code, status = "AI_PROVIDER_ERROR", 502


class ProviderModelNotFoundError(AIError):
    """
    HTTP 404 on chat/completions: the configured model is not available at the
    provider (for a local Ollama server: the model was never pulled). Never
    retried: installing a model is an administrator action, not a transient
    fault. The message names no model, provider or command.
    """

    code, status = "AI_MODEL_UNAVAILABLE", 503
    message = "The configured AI model is not available on the AI server."


class ProviderUnavailableError(AIError):
    """A server error or broken response. Retried only if documented as a rejection."""

    code, status = "AI_PROVIDER_ERROR", 502
    message = "The AI provider is temporarily unavailable."


class ProviderTimeoutError(AIError):
    """A read or write timeout: the request may have been (partly) processed."""

    code, status = "AI_TIMEOUT", 504
    message = "The AI provider took too long to respond."
    default_transmitted = "assumed"


class ProviderRateLimitError(AIError):
    """A documented rejection (HTTP 429): safe to retry after `retry_after`."""

    code, status = "AI_RATE_LIMITED", 429
    message = "The AI provider's usage limit has been reached. Please try again later."
    default_retry_safe = True


class ProviderQuotaExhaustedError(AIError):
    code, status = "AI_QUOTA_EXHAUSTED", 429
    message = "The AI provider's quota for this period has been used up. Please try again later."


class ProviderContentBlockedError(AIError):
    code, status = "AI_CONTENT_BLOCKED", 422
    message = "The AI provider declined to process this request."
