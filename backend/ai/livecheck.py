"""
Safe live provider diagnostic (Phase 1 of the cloud-provider work).

    python -m backend.ai.livecheck --provider groq --confirm-live
    python -m backend.ai.livecheck --provider gemini --confirm-live [--model gemini-free/gemini-2.5-flash-lite]

What it does: sends EXACTLY ONE small request with invented, synthetic text
(the same diagnostic page as the mock self-check) to ONE cloud provider, then
reports metadata only:
  PASS/FAIL, provider and model, latency, input/output token counts (if the
  provider reports them), rate-limit headers (if the provider sends them),
  and whether the response passed validation.

Why it does not use AIService.run_task: run_task retries certain failures
(up to 2 times) and makes one repair request for invalid output. That is
right for the application, but here every extra request would consume API
quota. This command therefore builds the request from the SAME production
pieces (catalog, policy engine, prompt envelope, provider schema, the shared
adapter, strict pydantic validation, grounding) and calls the adapter ONCE.
The adapter itself never retries.

Safety:
  * refuses to do anything (not even read a key) without --confirm-live;
  * cloud providers only (groq, gemini): Ollama and the test fake are not
    choices here; their configuration is untouched;
  * the data is SYNTHETIC and the policy check uses the strict `default`
    profile regardless of DATA_POLICY_PROFILE (synthetic data needs no
    consent there); a refusal sends nothing;
  * independent of AI_ENABLED, which it neither reads nor changes: the
    application's AI stays exactly as configured;
  * writes nothing to the database: no usage record, no consent, no call
    record (usage stays in this process's memory and is printed);
  * never prints or logs the API key, the prompt or the response content.
    Errors are shown as a code plus, at most, the adapter's content-free
    "HTTP <status> <type>" detail.
"""

import argparse
import re
import sys
import time
from collections.abc import Callable, Mapping

from backend.ai import errors
from backend.ai.credentials import credential_environment
from backend.ai.grounding import ground_output
from backend.ai.prompts import build_messages, collect
from backend.ai.registry import ProviderRegistry
from backend.ai.schema_dialects import to_provider_schema
from backend.ai.selfcheck import diagnostic_input, diagnostic_task
from backend.ai.types import AIMessage, AIRequest
from backend.ai.validation import OutputValidationFailure, validate_output
from backend.ai.context_budget import fit
from backend.policy.engine import PolicyEngine
from backend.shared.ai_catalog import AICatalog, load_catalog

CLOUD_PROVIDERS = ("groq", "gemini")
# The ONLY error-detail shapes ever printed. Each is built by the adapter from
# fixed text, an HTTP status, sanitized provider type/code tokens or an
# exception CLASS name; never from a message, header, URL, prompt or reply.
_SAFE_DETAILS = (
    re.compile(r"^HTTP \d{3} [A-Za-z0-9_.\-]{0,40}( code=[A-Za-z0-9_.\-]{1,40})?$"),
    re.compile(r"^[A-Z][A-Za-z]{2,40}$"),               # e.g. DecodingError, RemoteProtocolError
    re.compile(r"^redirect refused \(\d{3}\)$"),
    re.compile(r"^(malformed response body|attempt deadline exceeded)$"),
)
_REACHED = {"yes": "yes", "no": "no", "assumed": "possibly"}
# Grounding reason codes (backend/ai/grounding.py): fixed internal strings that
# name WHICH rule an item failed, never the quote or any output text. Only these
# are printed; an unknown code is left out rather than echoed.
GROUNDING_REASONS = frozenset({
    "page_not_supplied", "quote_too_short", "offsets_do_not_match_quote", "quote_not_found_on_page",
    "no_thesis_evidence", "citation_in_free_text", "external_evidence_not_allowed", "work_not_supplied",
    "full_text_not_available_in_v1", "basis_not_available_for_work", "quote_requires_abstract_basis",
    "quote_not_found_in_abstract",
})


def default_model_key(catalog: AICatalog, provider: str) -> str:
    """The first catalog model whose destination uses this provider."""
    return next(key for key, model in catalog.models.items()
                if catalog.destinations[model.destination].provider == provider)


def _safe_detail(error: errors.AIError) -> str:
    detail = error.detail or ""
    return f" ({detail})" if any(pattern.match(detail) for pattern in _SAFE_DETAILS) else ""


def _grounding_reasons(error: errors.AIGroundingFailedError) -> str:
    """The known reason codes from the detail '...; dropped: a,b' ('' if none or any is unknown)."""
    _, _, listed = (error.detail or "").partition("; dropped: ")
    codes = [code for code in listed.split(",") if code]
    return ", ".join(codes) if codes and all(code in GROUNDING_REASONS for code in codes) else ""


def _rate_limit_lines(info) -> list[str]:
    if info is None:
        return ["rate limits: not reported by this provider"]
    names = {
        "limit_requests_day": "requests/day limit", "remaining_requests_day": "requests/day remaining",
        "reset_requests_seconds": "requests reset (s)", "limit_tokens_minute": "tokens/min limit",
        "remaining_tokens_minute": "tokens/min remaining", "reset_tokens_seconds": "tokens reset (s)",
    }
    values = [f"{label}={getattr(info, field)}" for field, label in names.items()
              if getattr(info, field) is not None]
    return ["rate limits: " + (", ".join(values) if values else "none reported")]


def run(provider: str, *, model_key: str | None = None, catalog: AICatalog | None = None,
        environ: Mapping[str, str] | None = None, transport=None, terms_max_age_days: int | None = None,
        clock: Callable[[], float] = time.perf_counter, out=print) -> bool:
    """
    One live diagnostic request. `transport` (an httpx.MockTransport) and
    `environ` are injected by tests only; by default the real network and the
    real environment/.env are used.
    """
    if provider not in CLOUD_PROVIDERS:
        raise ValueError(f"provider must be one of {CLOUD_PROVIDERS}")
    catalog = catalog or load_catalog()
    model_key = model_key or default_model_key(catalog, provider)
    model = catalog.models.get(model_key)
    if model is None or catalog.destinations[model.destination].provider != provider:
        out(f"FAIL  provider={provider} model={model_key}: not a {provider} model in config/ai.toml")
        return False
    destination = catalog.destinations[model.destination]
    header = f"provider={provider} model={model.key} ({model.provider_model})"

    def fail(reason: str) -> bool:
        out(f"FAIL  {header}")
        out(f"    reason: {reason}")
        return False

    # 1. The content: the self-check's invented diagnostic page (classified synthetic THERE,
    #    in selfcheck.py; this module never assigns a data class itself).
    spec = diagnostic_task()
    task_input = diagnostic_input()
    collected = collect(task_input)

    # 2. Policy, exactly as the application decides it (the class is derived from the content
    #    actually sent, as AIService does), on the STRICT default profile.
    if terms_max_age_days is None:
        from backend.config import settings
        terms_max_age_days = settings.ai_terms_max_age_days
    policy = PolicyEngine(catalog=catalog, profile="default", terms_max_age_days=terms_max_age_days)
    decision = policy.authorize(destination=destination.key, data_class=collected.data_class,
                                purpose=spec.purpose, user_id=0)
    if decision.outcome != "allow":
        return fail(f"refused by the data policy before sending ({decision.outcome}: {decision.reason})")

    # 3. The request: the production prompt envelope and provider schema.
    system, user = build_messages(spec, task_input, collected)
    messages = [system, user] if model.supports_system_role else \
        [AIMessage("user", f"{system.content}\n\n{user.content}")]
    if not fit(messages, model, spec.max_output_tokens).fits:
        return fail("the diagnostic prompt does not fit this model's context (nothing sent)")
    response_format = model.structured_output
    request = AIRequest(
        model=model.provider_model, messages=tuple(messages), max_output_tokens=spec.max_output_tokens,
        temperature=spec.temperature if model.supports_temperature else None,
        timeout_seconds=float(max(spec.timeout_seconds, model.timeout_seconds)),
        response_format=response_format, json_schema=to_provider_schema(spec.output_model, response_format),
        options=dict(model.request_options))

    # 4. The adapter (reads only this provider's key variable). Exactly one call.
    environ = credential_environment() if environ is None else environ
    registry = ProviderRegistry(catalog, environ=environ, transport=transport)
    try:
        try:
            adapter = registry.get(destination.provider)
        except errors.AIError as error:      # e.g. the key variable is not set (named, never shown)
            return fail(f"{error.code}: {error.detail}")
        started = clock()
        try:
            response = adapter.generate(request)
        except errors.AIError as error:
            latency = clock() - started
            out(f"FAIL  {header}")
            out(f"    request: sent once, failed after {latency:.2f} s: {error.code}{_safe_detail(error)}")
            out(f"    reached the provider: {_REACHED.get(error.transmitted, 'possibly')}")
            for line in _rate_limit_lines(error.rate_limits):
                out(f"    {line}")
            out("    validation: not reached")
            return False
        latency = clock() - started
    finally:
        registry.close()

    # 5. Validation (no repair request): finish reason, strict schema, then grounding.
    if response.tool_calls:
        validation, ok = "failed (the provider returned tool calls; none were offered)", False
    elif response.finish_reason == "content_filter":
        validation, ok = "failed (blocked by the provider's content filter)", False
    elif response.finish_reason == "length":
        validation, ok = "failed (output cut off at the token limit)", False
    else:
        returned = None
        try:
            output = validate_output(response.text, spec.output_model)
            returned = len(output.items)                 # counted before grounding drops any item
            report = ground_output(output, collected, spec.guardrails)
            ok = report.quotes_located >= 1
            validation = (f"passed (schema valid, {report.quotes_located} quote(s) located in the synthetic page)"
                          if ok else "failed (schema valid, but no quote could be located)")
        except OutputValidationFailure as failure:
            validation, ok = f"failed (did not match the schema: {len(failure.errors)} problem(s))", False
        except errors.AIGroundingFailedError as error:
            reasons = _grounding_reasons(error)
            validation = (f"failed ({error.code}: 0 of {returned} item(s) grounded"
                          f"{'; ' + reasons if reasons else ''})")
            ok = False
        except errors.AIError as error:
            validation, ok = f"failed ({error.code})", False

    out(f"{'PASS' if ok else 'FAIL'}  {header}")
    out(f"    latency: {latency:.2f} s (one request, no retries)")
    out(f"    tokens: input={response.usage.input_tokens if response.usage.input_tokens is not None else 'not reported'}"
        f", output={response.usage.output_tokens if response.usage.output_tokens is not None else 'not reported'}")
    for line in _rate_limit_lines(response.rate_limits):
        out(f"    {line}")
    out(f"    validation: {validation}")
    return ok


def main(argv=None, *, environ: Mapping[str, str] | None = None, transport=None, out=print) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m backend.ai.livecheck",
        description="Send ONE synthetic diagnostic request to one cloud AI provider and report metadata only.")
    parser.add_argument("--provider", required=True, choices=CLOUD_PROVIDERS)
    parser.add_argument("--model", help="catalog model key (default: the provider's first model in config/ai.toml)")
    parser.add_argument("--confirm-live", action="store_true",
                        help="required: you confirm one real request may be sent to this provider")
    args = parser.parse_args(argv)

    if not args.confirm_live:
        out("Refused: this sends ONE real request to an external provider. Add --confirm-live to proceed. "
            "Nothing was read or sent.")
        return 2
    out("ThesisGuard live provider diagnostic: ONE synthetic request, metadata only, nothing stored")
    return 0 if run(args.provider, model_key=args.model, environ=environ, transport=transport, out=out) else 1


if __name__ == "__main__":
    sys.exit(main())
