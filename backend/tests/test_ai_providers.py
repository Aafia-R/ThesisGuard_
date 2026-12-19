"""
CP6a provider integration, fully mocked.

Every HTTP exchange uses httpx.MockTransport (no sockets are opened, and the
session-wide network guard stays active). No real credentials are read: mock
adapters use a placeholder, and credential validation is tested with explicit
fake environments, never os.environ or the real .env.
"""

import json
import logging

import httpx
import pytest

from backend.ai import errors
from backend.ai.credentials import is_loopback_url, resolve_api_key, resolve_base_url
from backend.ai.providers.openai_compatible import (
    OpenAICompatibleProvider, parse_duration, parse_rate_limit_headers,
)
from backend.ai.rate_limits import RateLimiter
from backend.ai.registry import PLACEHOLDER_CREDENTIAL, ProviderRegistry
from backend.ai.usage_gate import EphemeralUsageGate
from backend.ai.service import Actor, AIConfig, AIService
from backend.ai.setup import AIConfigurationError, check_ai_startup, verified_local_destinations
from backend.ai.selfcheck import main as selfcheck_main, mock_completion
from backend.ai.tasks import TaskRegistry
from backend.ai.types import AIMessage, AIRequest, RateLimitInfo
from backend.config import Settings
from backend.policy.engine import PolicyEngine
from backend.shared.ai_catalog import RateLimits, load_catalog
from backend.tests.ai_support import (
    TODAY, GrantedConsent, draft_input, make_task, output_json, question,
)

CATALOG = load_catalog()
SENTINEL_KEY = "SENTINEL-API-KEY-should-never-appear-0451"
ALL_UNKNOWN = RateLimits("unknown", "unknown", "unknown", "unknown", "", "")
MODEL_FOR = {
    "groq": "groq-free/gpt-oss-120b",
    "gemini": "gemini-free/gemini-2.5-flash-lite",
    "ollama": "ollama/qwen3:14b",
}


def request(**overrides) -> AIRequest:
    values = dict(model="m", messages=(AIMessage("system", "s"), AIMessage("user", "u")),
                  max_output_tokens=500, temperature=0.2, timeout_seconds=60.0,
                  response_format="json_schema_strict", json_schema={"type": "object"},
                  options={"reasoning_effort": "low"})
    values.update(overrides)
    return AIRequest(**values)


def adapter(provider: str, handler, api_key=SENTINEL_KEY) -> OpenAICompatibleProvider:
    config = CATALOG.providers[provider]
    return OpenAICompatibleProvider(
        name=provider, config=config, base_url=resolve_base_url(config, {}),
        api_key=api_key if config.auth == "bearer" else None,
        transport=httpx.MockTransport(handler),
    )


def responder(response):
    seen = []

    def handler(req):
        seen.append(req)
        if isinstance(response, Exception):
            raise response
        return response(req) if callable(response) else response
    return handler, seen


# --- Request shape per provider ------------------------------------------------------


@pytest.mark.parametrize("provider, host, auth, tokens_field", [
    ("groq", "api.groq.com", True, "max_completion_tokens"),
    ("gemini", "generativelanguage.googleapis.com", True, "max_tokens"),
    ("ollama", "127.0.0.1", False, "max_tokens"),
])
def test_request_shape_per_provider(provider, host, auth, tokens_field):
    handler, seen = responder(mock_completion(provider, "m", "{}"))
    adapter(provider, handler).generate(request())

    sent = seen[0]
    body = json.loads(sent.content)
    assert sent.url.host == host and sent.url.path.endswith("/chat/completions")
    assert (sent.headers.get("authorization") == f"Bearer {SENTINEL_KEY}") is auth
    assert body[tokens_field] == 500 and ({"max_tokens", "max_completion_tokens"} - {tokens_field}).isdisjoint(body)
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "thesisguard_output", "schema": {"type": "object"}, "strict": True},
    }
    assert body["reasoning_effort"] == "low"
    assert set(body) <= {"model", "messages", tokens_field, "temperature", "response_format", "reasoning_effort"}
    assert "tools" not in body


def test_optional_request_fields():
    handler, seen = responder(mock_completion("gemini", "m", "{}"))
    adapter("gemini", handler).generate(request(temperature=None, response_format="json_schema", options={}))
    body = json.loads(seen[0].content)
    assert "temperature" not in body and "reasoning_effort" not in body
    assert body["response_format"]["json_schema"]["strict"] is False

    handler, seen = responder(mock_completion("gemini", "m", "{}"))
    adapter("gemini", handler).generate(request(response_format="json_object", json_schema=None))
    assert json.loads(seen[0].content)["response_format"] == {"type": "json_object"}


# --- Response parsing -----------------------------------------------------------------


def test_response_parsing_with_usage_and_groq_rate_limit_headers():
    handler, _ = responder(mock_completion("groq", "openai/gpt-oss-120b", '{"a": 1}'))
    response = adapter("groq", handler).generate(request())
    assert response.text == '{"a": 1}' and response.finish_reason == "stop"
    assert (response.usage.input_tokens, response.usage.output_tokens) == (120, 40)
    assert response.rate_limits.limit_tokens_minute == 8000
    assert response.rate_limits.remaining_requests_day == 999
    assert response.rate_limits.reset_requests_seconds == pytest.approx(86.4)


@pytest.mark.parametrize("body, expect", [
    ({"choices": [{"message": {"content": "x"}, "finish_reason": "length"}]}, {"finish_reason": "length", "usage": None}),
    ({"choices": [{"message": {"content": None, "tool_calls": [{"id": "t"}]}, "finish_reason": "tool_calls"}]},
     {"tool_calls": True, "text": ""}),
])
def test_response_parsing_variants(body, expect):
    handler, _ = responder(httpx.Response(200, json=body))
    response = adapter("ollama", handler).generate(request())
    if "finish_reason" in expect:
        assert response.finish_reason == "length" and response.usage.input_tokens is None
    if "tool_calls" in expect:
        assert response.tool_calls is True and response.text == ""


@pytest.mark.parametrize("raw", [
    httpx.Response(200, text="<html>not json</html>"),
    httpx.Response(200, json={"choices": []}),
    httpx.Response(200, json={"unexpected": True}),
])
def test_malformed_bodies_are_ambiguous_provider_errors(raw):
    handler, _ = responder(raw)
    with pytest.raises(errors.ProviderUnavailableError) as caught:
        adapter("groq", handler).generate(request())
    assert caught.value.retry_safe is False


# --- Error classification: what may be retried ------------------------------------------


def _req():
    return httpx.Request("POST", "https://example.invalid")


@pytest.mark.parametrize("provider, failure, error_type, retry_safe, transmitted", [
    ("groq", httpx.ConnectError("refused", request=_req()), errors.ProviderConnectionError, True, "no"),
    ("groq", httpx.ConnectTimeout("t", request=_req()), errors.ProviderConnectionError, True, "no"),
    ("groq", httpx.PoolTimeout("t", request=_req()), errors.ProviderConnectionError, True, "no"),
    ("groq", httpx.WriteTimeout("t", request=_req()), errors.ProviderTimeoutError, False, "assumed"),
    ("groq", httpx.ReadTimeout("t", request=_req()), errors.ProviderTimeoutError, False, "assumed"),
    ("groq", httpx.RemoteProtocolError("dropped", request=_req()), errors.ProviderUnavailableError, False, "assumed"),
    ("groq", httpx.Response(401, json={"error": {"type": "invalid_api_key"}}), errors.ProviderAuthError, False, "yes"),
    ("gemini", httpx.Response(403, json={"error": {"status": "PERMISSION_DENIED"}}), errors.ProviderAuthError, False, "yes"),
    ("groq", httpx.Response(400, json={"error": {"type": "invalid_request_error"}}), errors.ProviderBadRequestError, False, "yes"),
    # CP14: 404 on chat/completions = the model is not available (Ollama: not pulled); never retried.
    ("ollama", httpx.Response(404, json={"error": {"message": 'model "qwen3:8b" not found, try pulling it first',
                                                   "type": "api_error"}}),
     errors.ProviderModelNotFoundError, False, "yes"),
    ("groq", httpx.Response(404, json={"error": {"type": "model_not_found"}}), errors.ProviderModelNotFoundError, False, "yes"),
    ("ollama", httpx.Response(422, json={"error": {}}), errors.ProviderBadRequestError, False, "yes"),
    ("groq", httpx.Response(413, json={"error": {}}), errors.AIContextTooLongError, False, "yes"),
    ("gemini", httpx.Response(402, json={"error": {}}), errors.ProviderQuotaExhaustedError, False, "yes"),
    ("groq", httpx.Response(429, headers={"retry-after": "4"}, json={"error": {"type": "rate_limit"}}),
     errors.ProviderRateLimitError, True, "yes"),
    ("gemini", httpx.Response(429, json={"error": {"status": "RESOURCE_EXHAUSTED",
                                                   "message": "You exceeded your current quota (per day)"}}),
     errors.ProviderQuotaExhaustedError, False, "yes"),
    ("groq", httpx.Response(498, json={"error": {}}), errors.ProviderUnavailableError, True, "yes"),     # documented
    ("ollama", httpx.Response(503, json={"error": {}}), errors.ProviderUnavailableError, True, "yes"),   # documented
    ("gemini", httpx.Response(503, json={"error": {}}), errors.ProviderUnavailableError, False, "yes"),  # not guaranteed
    ("groq", httpx.Response(503, json={"error": {}}), errors.ProviderUnavailableError, False, "yes"),
    ("groq", httpx.Response(500, json={"error": {}}), errors.ProviderUnavailableError, False, "yes"),
    ("groq", httpx.Response(502, json={"error": {}}), errors.ProviderUnavailableError, False, "yes"),
])
def test_failure_classification(provider, failure, error_type, retry_safe, transmitted):
    handler, _ = responder(failure)
    with pytest.raises(error_type) as caught:
        adapter(provider, handler).generate(request())
    assert caught.value.retry_safe is retry_safe
    assert caught.value.transmitted == transmitted


def test_retry_after_is_parsed_and_http_dates_are_not_trusted():
    handler, _ = responder(httpx.Response(429, headers={"retry-after": "2.5"}, json={}))
    with pytest.raises(errors.ProviderRateLimitError) as caught:
        adapter("groq", handler).generate(request())
    assert caught.value.retry_after == 2.5

    handler, _ = responder(httpx.Response(429, headers={"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}, json={}))
    with pytest.raises(errors.ProviderRateLimitError) as caught:
        adapter("groq", handler).generate(request())
    assert caught.value.retry_after is None


def test_duration_parsing():
    assert parse_duration("7.66s") == pytest.approx(7.66)
    assert parse_duration("2m59.56s") == pytest.approx(179.56)
    assert parse_duration("1h2m") == pytest.approx(3720)
    assert parse_duration("120ms") == pytest.approx(0.12)
    assert parse_duration("12") == 12.0
    assert parse_duration("soon") is None and parse_duration(None) is None


def test_headers_are_only_read_for_documented_dialects():
    headers = httpx.Headers({"x-ratelimit-limit-tokens": "8000"})
    assert parse_rate_limit_headers("groq", headers).limit_tokens_minute == 8000
    assert parse_rate_limit_headers("none", headers) is None


# --- End-to-end run_task for each provider configuration (mocked) --------------------------


def service_for(provider, responses, *, sleeps=None, profile="default", consent=None):
    model = CATALOG.models[MODEL_FOR[provider]]
    queue = list(responses)
    seen = []

    def handler(req):
        seen.append(req)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    registry = ProviderRegistry(CATALOG, environ={}, transport=httpx.MockTransport(handler),
                                placeholder_credentials=True, require_injected_transport=True)
    tasks = TaskRegistry()
    tasks.register(make_task(max_output_tokens=800))
    policy = PolicyEngine(catalog=CATALOG, profile=profile, today=TODAY, consent=consent or GrantedConsent(),
                          verified_local_destinations=verified_local_destinations(CATALOG, {}))
    service = AIService(
        config=AIConfig(enabled=True, default_model=model.key), catalog=CATALOG,
        policy=policy, usage=EphemeralUsageGate(policy),
        providers=registry, tasks=tasks,
        sleep=(sleeps.append if sleeps is not None else (lambda _: None)),
    )
    return service, seen


def consenting(provider):
    from backend.shared.data_classification import DataClass
    destination = CATALOG.models[MODEL_FOR[provider]].destination
    return GrantedConsent((7, destination, "viva_preparation", DataClass.CONFIDENTIAL))


@pytest.mark.parametrize("provider", ["groq", "gemini", "ollama"])
def test_full_pipeline_through_each_provider_configuration(provider):
    good = mock_completion(provider, "m", output_json())
    profile = "default" if provider == "ollama" else "fyp_demo"     # confidential needs fyp_demo + consent for cloud
    service, seen = service_for(provider, [good], profile=profile, consent=consenting(provider))

    result = service.run_task("test_question_draft", draft_input(), actor=Actor(7))

    assert result.grounding.quotes_located == 1
    assert result.provenance.model_key == MODEL_FOR[provider]
    assert (result.provenance.input_tokens, result.provenance.output_tokens) == (120, 40)
    body = json.loads(seen[0].content)
    schema = body["response_format"]["json_schema"]["schema"]
    assert schema["additionalProperties"] is False                       # provider schema, converted
    assert body["response_format"]["json_schema"]["strict"] is (provider == "groq")


def test_cloud_provider_without_consent_sends_nothing():
    service, seen = service_for("groq", [], profile="fyp_demo")
    with pytest.raises(errors.DataPolicyConsentRequiredError):
        service.run_task("test_question_draft", draft_input(), actor=Actor(7))
    assert seen == []


def test_pipeline_retries_only_documented_rejections():
    sleeps = []
    service, seen = service_for("groq", [
        httpx.ConnectError("refused", request=_req()),
        httpx.Response(498, json={"error": {}}),
        mock_completion("groq", "m", output_json()),
    ], sleeps=sleeps, profile="fyp_demo", consent=consenting("groq"))
    assert service.run_task("test_question_draft", draft_input(), actor=Actor(7)).provenance.attempts == 3
    assert len(seen) == 3

    for ambiguous in (httpx.ReadTimeout("t", request=_req()), httpx.WriteTimeout("t", request=_req()),
                      httpx.Response(503, json={})):
        service, seen = service_for("groq", [ambiguous, mock_completion("groq", "m", output_json())],
                                    profile="fyp_demo", consent=consenting("groq"))
        with pytest.raises(errors.AIError):
            service.run_task("test_question_draft", draft_input(), actor=Actor(7))
        assert len(seen) == 1                                                # never sent twice


def test_truncated_output_is_not_repaired():
    service, seen = service_for("ollama", [mock_completion("ollama", "m", '{"questions": [', finish_reason="length")])
    with pytest.raises(errors.AIOutputTruncatedError):
        service.run_task("test_question_draft", draft_input(), actor=Actor(7))
    assert len(seen) == 1


# --- CP14: local-model behaviour, all mocked (no Ollama involved) --------------------------------------------


def test_a_missing_model_is_model_unavailable_and_not_retried():
    missing = httpx.Response(404, json={"error": {"message": 'model "qwen3:14b" not found, try pulling it first'}})
    service, seen = service_for("ollama", [missing, mock_completion("ollama", "m", output_json())])
    with pytest.raises(errors.ProviderModelNotFoundError) as caught:
        service.run_task("test_question_draft", draft_input(), actor=Actor(7))
    assert len(seen) == 1                                                    # pulling a model takes minutes
    assert caught.value.code == "AI_MODEL_UNAVAILABLE" and caught.value.status_code == 503
    # Safe for students: no provider internals, model names or commands.
    assert all(word not in caught.value.message.lower() for word in ("ollama", "qwen", "pull", "404"))


def test_ollama_503_then_success_is_retried_once_on_the_same_model():
    sleeps = []
    service, seen = service_for("ollama", [httpx.Response(503, json={"error": {}}),
                                           mock_completion("ollama", "m", output_json())], sleeps=sleeps)
    result = service.run_task("test_question_draft", draft_input(), actor=Actor(7))
    assert result.provenance.attempts == 2 and len(seen) == 2 and sleeps == [1.0]
    assert {json.loads(r.content)["model"] for r in seen} == {CATALOG.models[MODEL_FOR["ollama"]].provider_model}


def test_ollama_body_carries_reasoning_effort_none_and_the_json_schema_with_defs():
    service, seen = service_for("ollama", [mock_completion("ollama", "m", output_json())])
    service.run_task("test_question_draft", draft_input(), actor=Actor(7))
    body = json.loads(seen[0].content)
    assert body["reasoning_effort"] == "none"                               # no thinking requested
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is False        # Ollama: json_schema, not strict
    schema = body["response_format"]["json_schema"]["schema"]
    assert "$defs" in schema and "$ref" in json.dumps(schema["properties"])  # nested models reach the server as is
    assert "tools" not in body and "think" not in body


def test_a_reasoning_field_outside_content_is_ignored():
    reply = {"choices": [{"finish_reason": "stop", "message": {
        "role": "assistant", "content": '{"a": 1}', "reasoning": "I think {the answer} is {\"a\": 2}"}}]}
    handler, _ = responder(httpx.Response(200, json=reply))
    response = adapter("ollama", handler).generate(request())
    assert response.text == '{"a": 1}'


def test_a_length_cut_after_thinking_is_truncated_not_repaired():
    cut = mock_completion("ollama", "m", "<think>Let me consider the design of the study", finish_reason="length")
    service, seen = service_for("ollama", [cut, mock_completion("ollama", "m", output_json())])
    with pytest.raises(errors.AIOutputTruncatedError):
        service.run_task("test_question_draft", draft_input(), actor=Actor(7))
    assert len(seen) == 1


def test_missing_usage_is_tolerated():
    service, _ = service_for("ollama", [mock_completion("ollama", "m", output_json(), usage=False)])
    result = service.run_task("test_question_draft", draft_input(), actor=Actor(7))
    assert result.provenance.input_tokens is None


def test_quota_exhaustion_is_not_retried():
    service, seen = service_for("gemini", [
        httpx.Response(429, json={"error": {"status": "RESOURCE_EXHAUSTED", "message": "quota exceeded per day"}}),
        mock_completion("gemini", "m", output_json()),
    ], profile="fyp_demo", consent=consenting("gemini"))
    with pytest.raises(errors.ProviderQuotaExhaustedError):
        service.run_task("test_question_draft", draft_input(), actor=Actor(7))
    assert len(seen) == 1


# --- Provider schema conversion through the real output model -------------------------------


def test_null_for_optional_field_becomes_absent_but_null_for_required_is_rejected():
    with_null = json.dumps({"questions": [{**question(), "external": None}]})
    service, _ = service_for("ollama", [mock_completion("ollama", "m", with_null)])
    result = service.run_task("test_question_draft", draft_input(), actor=Actor(7))
    assert result.output.questions[0].external == []          # original default applied

    bad = json.dumps({"questions": [{**question(), "category": None}]})
    service, seen = service_for("ollama", [mock_completion("ollama", "m", bad), mock_completion("ollama", "m", bad)])
    with pytest.raises(errors.AIInvalidOutputError):
        service.run_task("test_question_draft", draft_input(), actor=Actor(7))


# --- Rate limits: six separate concepts ------------------------------------------------------


def limits(**values):
    return RateLimits(**{**dict(rpm="unknown", tpm="unknown", rpd="unknown", tpd="unknown",
                                source="", checked=""), **values})


def test_tpm_is_not_a_context_limit_but_a_request_larger_than_tpm_never_fits():
    limiter = RateLimiter(clock=lambda: 100.0)
    assert limiter.plan("k", limits(tpm=8000), 7000) == 0.0                  # fits the minute budget
    with pytest.raises(errors.AIExceedsRateBudgetError):
        limiter.plan("k", limits(tpm=8000), 9000)                            # can never fit
    assert limiter.plan("k", ALL_UNKNOWN, 120000) == 0.0                     # unknown: no throttling


def test_limiter_spaces_calls_within_the_minute():
    now = [0.0]
    limiter = RateLimiter(clock=lambda: now[0])
    rl = limits(rpm=2, tpm=1000)
    limiter.record("k", 400)
    now[0] = 10.0
    limiter.record("k", 400)
    now[0] = 20.0
    assert limiter.plan("k", rl, 100) == pytest.approx(40.0)                 # rpm: wait for the oldest call
    now[0] = 61.0
    assert limiter.plan("k", rl, 700) == pytest.approx(9.0)                  # tpm: wait for tokens to free up


def test_daily_budgets_are_not_counted_in_process_but_live_headers_still_apply():
    # Since CP6b, rpd/tpd are enforced persistently in the authorisation
    # transaction (test_ai_usage.py), not by this in-process limiter.
    limiter = RateLimiter(clock=lambda: 0.0)
    limiter.record("k", 10)
    assert limiter.plan("k", limits(rpd=1, tpd=5), 10) == 0.0

    limiter.observe("k", RateLimitInfo(remaining_requests_day=0, reset_requests_seconds=60.0))
    with pytest.raises(errors.ProviderQuotaExhaustedError):       # provider says: none left today
        limiter.plan("k", ALL_UNKNOWN, 10)

    limiter = RateLimiter(clock=lambda: 0.0)
    limiter.record("k", 10, RateLimitInfo(limit_tokens_minute=500))           # header beats catalog
    with pytest.raises(errors.AIExceedsRateBudgetError):
        limiter.plan("k", limits(tpm=100000), 800)

    limiter.observe("k", RateLimitInfo(remaining_tokens_minute=0, reset_tokens_seconds=3.0))
    assert limiter.plan("k", ALL_UNKNOWN, 10) == pytest.approx(3.0)


def test_pipeline_refuses_locally_without_sending_when_waiting_is_too_long():
    service, seen = service_for("ollama", [])
    service.rate_limiter.observe("ollama/qwen3:14b",
                                 RateLimitInfo(remaining_tokens_minute=0, reset_tokens_seconds=600))
    with pytest.raises(errors.LocalRateLimitError):
        service.run_task("test_question_draft", draft_input(), actor=Actor(7))
    assert seen == []


# --- Credentials, endpoints and startup ------------------------------------------------------


def settings(**values):
    return Settings(jwt_secret_key="x" * 32, ai_enabled=True, **values)


def test_credentials_are_resolved_only_from_the_given_environment():
    groq = CATALOG.providers["groq"]
    assert resolve_api_key(groq, {"GROQ_API_KEY": " k "}) == "k"
    with pytest.raises(errors.AITaskNotConfiguredError) as caught:
        resolve_api_key(groq, {})
    assert "GROQ_API_KEY" in caught.value.detail
    assert resolve_api_key(CATALOG.providers["ollama"], {}) is None


def test_missing_key_for_configured_provider_is_a_startup_error_unused_provider_is_ignored():
    with pytest.raises(AIConfigurationError, match="GROQ_API_KEY"):
        check_ai_startup(settings(ai_default_model="groq-free/gpt-oss-120b"), environ={})

    warnings = check_ai_startup(settings(ai_default_model="groq-free/gpt-oss-120b"),
                                environ={"GROQ_API_KEY": SENTINEL_KEY})        # no GEMINI key: fine
    assert any("NOT been verified by a live call" in w for w in warnings)
    assert all(SENTINEL_KEY not in w for w in warnings)


def test_ollama_must_point_at_loopback():
    assert is_loopback_url("http://127.0.0.1:11434/v1") and not is_loopback_url("http://localhost:11434/v1")
    assert not is_loopback_url("http://192.168.1.20:11434/v1") and not is_loopback_url("http://ollama.example.com")

    assert check_ai_startup(settings(ai_default_model="ollama/qwen3:14b"), environ={}) != []
    with pytest.raises(AIConfigurationError, match="loopback"):
        check_ai_startup(settings(ai_default_model="ollama/qwen3:14b"),
                         environ={"OLLAMA_BASE_URL": "http://192.168.1.20:11434/v1"})
    assert "ollama_local" not in verified_local_destinations(CATALOG, {"OLLAMA_BASE_URL": "http://10.0.0.5:11434/v1"})


def test_startup_warns_about_the_ollama_server_context():
    """The catalog's 16K is a requirement on the server, which startup cannot (and does not) check."""
    warnings = check_ai_startup(settings(ai_default_model="ollama/qwen3:8b"), environ={})
    context = [w for w in warnings if "OLLAMA_CONTEXT_LENGTH=16384" in w]
    assert len(context) == 1 and "ollama/qwen3:8b" in context[0] and "not verified" in context[0]

    two = check_ai_startup(settings(ai_default_model="ollama/qwen3:8b",
                                    ai_task_models={"viva.evaluate_answer": "ollama/qwen3:4b"}), environ={})
    assert len([w for w in two if "OLLAMA_CONTEXT_LENGTH" in w]) == 2

    cloud = check_ai_startup(settings(ai_default_model="groq-free/gpt-oss-120b"),
                             environ={"GROQ_API_KEY": SENTINEL_KEY})
    assert not any("OLLAMA_CONTEXT_LENGTH" in w for w in cloud)


def test_startup_never_contacts_providers():
    calls = []
    registry = ProviderRegistry(CATALOG, environ={}, transport=httpx.MockTransport(lambda r: calls.append(r)),
                                placeholder_credentials=True)
    check_ai_startup(settings(ai_default_model="ollama/qwen3:14b"), providers=registry, environ={})
    assert calls == []          # a provider outage cannot affect startup: nothing is requested


def test_api_key_never_appears_in_logs_errors_or_records(caplog):
    handler, _ = responder(httpx.Response(401, json={"error": {"type": "invalid_api_key"}}))
    registry = ProviderRegistry(CATALOG, environ={"GROQ_API_KEY": SENTINEL_KEY},
                                transport=httpx.MockTransport(handler))
    tasks = TaskRegistry()
    tasks.register(make_task())
    policy = PolicyEngine(catalog=CATALOG, profile="fyp_demo", today=TODAY, consent=consenting("groq"))
    service = AIService(
        config=AIConfig(enabled=True, default_model="groq-free/gpt-oss-120b"), catalog=CATALOG,
        policy=policy, usage=EphemeralUsageGate(policy),
        providers=registry, tasks=tasks,
    )
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(errors.ProviderAuthError) as caught:
            service.run_task("test_question_draft", draft_input(), actor=Actor(7))
    assert SENTINEL_KEY not in caplog.text
    assert SENTINEL_KEY not in (caught.value.detail or "") and SENTINEL_KEY not in caught.value.message


# --- Mock-only safety of the registry and selfcheck -------------------------------------------


def test_placeholder_credentials_require_a_mock_transport():
    with pytest.raises(ValueError, match="mock"):
        ProviderRegistry(CATALOG, placeholder_credentials=True)


def test_mock_only_registry_refuses_network_capable_adapters():
    registry = ProviderRegistry(CATALOG, environ={"GROQ_API_KEY": "x"}, require_injected_transport=True)
    with pytest.raises(RuntimeError, match="mock-only"):
        registry.get("groq")


def test_placeholder_credential_is_used_only_with_the_mock():
    handler, seen = responder(mock_completion("groq", "m", "{}"))
    registry = ProviderRegistry(CATALOG, transport=httpx.MockTransport(handler), placeholder_credentials=True)
    registry.get("groq").generate(request())
    assert seen[0].headers["authorization"] == f"Bearer {PLACEHOLDER_CREDENTIAL}"


def test_selfcheck_requires_mock_and_passes_for_all_providers(capsys):
    assert selfcheck_main([]) == 2
    assert "not available" in capsys.readouterr().err
    assert selfcheck_main(["--mock"]) == 0
    output = capsys.readouterr().out
    for provider in ("groq", "gemini", "ollama"):
        assert f"[{provider}]" in output
    assert "FAIL" not in output and "BAD" not in output


# --- Compressed responses (found by the first real Groq diagnostic) --------------------------------------
# httpx asks for gzip by default and cloud APIs compress their JSON. The adapter
# streams the body (already decompressed) and rebuilds a response from it; that
# rebuilt response must not try to decompress the same bytes a second time.


def compressed(status: int, payload: dict, encoding: str = "gzip", headers=None) -> httpx.Response:
    import gzip
    import zlib
    raw = json.dumps(payload).encode()
    body = gzip.compress(raw) if encoding == "gzip" else zlib.compress(raw)
    return httpx.Response(status, content=body,
                          headers={"content-encoding": encoding, "content-type": "application/json", **(headers or {})})


def completion_body(content: str) -> dict:
    return {"id": "c", "model": "m", "choices": [{"index": 0, "finish_reason": "stop",
                                                  "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 40}}


@pytest.mark.parametrize("encoding", ["gzip", "deflate"])
def test_a_compressed_response_is_decoded_exactly_once(encoding):
    groq_headers = {"x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-tokens": "7900"}
    handler, seen = responder(compressed(200, completion_body('{"a": 1}'), encoding, groq_headers))
    response = adapter("groq", handler).generate(request())
    assert response.text == '{"a": 1}' and (response.usage.input_tokens, response.usage.output_tokens) == (120, 40)
    assert response.rate_limits.limit_tokens_minute == 8000 and len(seen) == 1


@pytest.mark.parametrize("failure, error_type, detail", [
    (compressed(401, {"error": {"type": "invalid_api_key"}}), errors.ProviderAuthError, "HTTP 401 invalid_api_key"),
    (compressed(404, {"error": {"type": "invalid_request_error", "code": "model_not_found"}}),
     errors.ProviderModelNotFoundError, "HTTP 404 invalid_request_error code=model_not_found"),
    (compressed(429, {"error": {"type": "rate_limit"}}, headers={"retry-after": "3"}),
     errors.ProviderRateLimitError, "HTTP 429 rate_limit"),
])
def test_a_compressed_error_keeps_its_status_and_type(failure, error_type, detail):
    handler, _ = responder(failure)
    with pytest.raises(error_type) as caught:
        adapter("groq", handler).generate(request())
    assert caught.value.detail == detail


@pytest.mark.parametrize("body, detail", [
    ({"error": {"type": "invalid_request_error", "code": "model_decommissioned",
                "message": "The prompt 'SECRET THESIS SENTENCE' is invalid"}},
     "HTTP 400 invalid_request_error code=model_decommissioned"),
    ({"error": {"code": 400, "message": "SECRET THESIS SENTENCE", "status": "INVALID_ARGUMENT"}},   # Gemini shape
     "HTTP 400 INVALID_ARGUMENT code=400"),
    ({"error": {"type": "invalid_request_error", "code": "invalid_request_error"}}, "HTTP 400 invalid_request_error"),
    ({"error": {"type": "x", "code": "bad code <script>SECRET THESIS SENTENCE and more and more text"}},
     "HTTP 400 x code=badcodescriptSECRETTHESISSENTENCEandmore"),
])
def test_error_detail_has_a_sanitized_provider_code_but_never_the_message(body, detail):
    handler, _ = responder(httpx.Response(400, json=body))
    with pytest.raises(errors.ProviderBadRequestError) as caught:
        adapter("groq", handler).generate(request())
    assert caught.value.detail == detail
    assert "SECRET THESIS SENTENCE" not in caught.value.detail


# --- Gemini 3.5 Flash-Lite through the full AIService pipeline (mocked) ------------------------------------


def test_gemini_35_flash_lite_through_the_pipeline_omits_temperature_and_reasoning_effort():
    """AIService.run_task builds the request from the catalog: no temperature, no reasoning_effort."""
    MODEL_FOR_BEFORE = MODEL_FOR["gemini"]
    MODEL_FOR["gemini"] = "gemini-free/gemini-3.5-flash-lite"
    try:
        service, seen = service_for("gemini", [mock_completion("gemini", "gemini-3.5-flash-lite", output_json())],
                                    profile="fyp_demo", consent=consenting("gemini"))
        result = service.run_task("test_question_draft", draft_input(), actor=Actor(7))
    finally:
        MODEL_FOR["gemini"] = MODEL_FOR_BEFORE
    body = json.loads(seen[0].content)
    assert result.provenance.model_key == "gemini-free/gemini-3.5-flash-lite"
    assert body["model"] == "gemini-3.5-flash-lite" and body["max_tokens"] == 800
    assert "temperature" not in body and "reasoning_effort" not in body
    assert body["response_format"]["json_schema"]["schema"]["additionalProperties"] is False
