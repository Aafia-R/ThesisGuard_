"""
Phase 1: the safe live provider diagnostic (backend/ai/livecheck.py).

Every exchange is answered by httpx.MockTransport: no socket is opened and
the session-wide network guard stays active. Keys are sentinels passed in an
explicit environment, never the real .env.
"""

import json
import logging
from collections.abc import Mapping

import httpx
import pytest
from sqlalchemy import text

from backend.ai import livecheck
from backend.ai.selfcheck import DIAGNOSTIC_PAGE, DIAGNOSTIC_QUOTE, good_diagnostic_output, mock_completion
from backend.database.connection import SessionLocal
from backend.shared.ai_catalog import load_catalog

CATALOG = load_catalog()
GROQ_KEY = "SENTINEL-GROQ-KEY-must-never-be-printed-7731"
GEMINI_KEY = "SENTINEL-GEMINI-KEY-must-never-be-printed-4410"
ENVIRON = {"GROQ_API_KEY": GROQ_KEY, "GEMINI_API_KEY": GEMINI_KEY}
QUESTION = "How were the imaginary participants selected for this synthetic study?"   # in the mocked reply


class RecordingEnviron(Mapping):
    """Records every key lookup, so a test can prove nothing was read."""

    def __init__(self, values):
        self.values, self.reads = dict(values), []

    def __getitem__(self, key):
        self.reads.append(key)
        return self.values[key]

    def get(self, key, default=None):
        self.reads.append(key)
        return self.values.get(key, default)

    def __iter__(self):
        return iter(self.values)

    def __len__(self):
        return len(self.values)


def responder(*responses):
    queue, seen = list(responses), []

    def handler(request):
        seen.append(request)
        item = queue.pop(0) if queue else httpx.Response(500, json={"error": {"type": "unexpected_second_call"}})
        if isinstance(item, Exception):
            raise item
        return item
    return httpx.MockTransport(handler), seen


def run_cli(argv, transport, environ=ENVIRON):
    lines = []
    code = livecheck.main(argv, environ=environ, transport=transport, out=lines.append)
    return code, "\n".join(lines)


def call_records() -> int:
    with SessionLocal() as db:
        return db.execute(text("SELECT count(*) FROM ai_call_records")).scalar()


def assert_no_secrets_or_content(output: str):
    for secret in (GROQ_KEY, GEMINI_KEY, DIAGNOSTIC_PAGE, DIAGNOSTIC_QUOTE, QUESTION, "Diagnostic page"):
        assert secret not in output


# --- Refusals: nothing read, nothing sent -------------------------------------------------------------


def test_without_confirm_live_nothing_is_read_or_sent():
    transport, seen = responder(mock_completion("groq", "m", good_diagnostic_output()))
    environ = RecordingEnviron(ENVIRON)
    code, output = run_cli(["--provider", "groq"], transport, environ)
    assert code == 2 and "--confirm-live" in output
    assert seen == [] and environ.reads == []                             # no key was even looked up


@pytest.mark.parametrize("argv", [["--confirm-live"], ["--provider", "ollama", "--confirm-live"],
                                  ["--provider", "fake", "--confirm-live"]])
def test_a_cloud_provider_must_be_named_explicitly(argv):
    transport, seen = responder()
    with pytest.raises(SystemExit) as exited:
        run_cli(argv, transport)
    assert exited.value.code == 2 and seen == []


def test_a_model_of_another_provider_is_refused_before_sending():
    transport, seen = responder()
    code, output = run_cli(["--provider", "groq", "--model", "gemini-free/gemini-2.5-flash-lite",
                            "--confirm-live"], transport)
    assert code == 1 and "not a groq model" in output and seen == []
    code, _ = run_cli(["--provider", "gemini", "--model", "ollama/qwen3:8b", "--confirm-live"], transport)
    assert code == 1 and seen == []


def test_a_missing_key_is_named_but_nothing_is_sent():
    transport, seen = responder()
    code, output = run_cli(["--provider", "groq", "--confirm-live"], transport, environ={})
    assert code == 1 and "FAIL" in output and "GROQ_API_KEY" in output and seen == []


def test_a_policy_refusal_sends_nothing():
    """Stale privacy facts are refused exactly as in the application (nothing is weakened)."""
    transport, seen = responder(mock_completion("groq", "m", good_diagnostic_output()))
    lines = []
    ok = livecheck.run("groq", environ=ENVIRON, transport=transport, terms_max_age_days=0, out=lines.append)
    assert not ok and seen == [] and "refused by the data policy" in "\n".join(lines)


# --- One request, metadata only ---------------------------------------------------------------------


@pytest.mark.parametrize("provider, key, host, strict", [
    ("groq", GROQ_KEY, "api.groq.com", True),
    ("gemini", GEMINI_KEY, "generativelanguage.googleapis.com", False),
])
def test_a_valid_response_passes_with_exactly_one_request(provider, key, host, strict, caplog):
    caplog.set_level(logging.DEBUG)
    model = CATALOG.models[livecheck.default_model_key(CATALOG, provider)]
    transport, seen = responder(mock_completion(provider, model.provider_model, good_diagnostic_output()))
    before = call_records()
    code, output = run_cli(["--provider", provider, "--confirm-live"], transport)

    assert code == 0 and output.splitlines()[1].startswith("PASS")
    assert f"provider={provider} model={model.key} ({model.provider_model})" in output
    assert "latency:" in output and "input=120, output=40" in output
    assert "validation: passed" in output and "1 quote(s) located" in output
    assert len(seen) == 1                                                  # exactly one request
    request = seen[0]
    assert request.url.host == host and request.url.path.endswith("/chat/completions")
    assert request.headers["authorization"] == f"Bearer {key}"             # the key is used, never shown
    body = json.loads(request.content)
    assert body["model"] == model.provider_model and "tools" not in body
    assert body["response_format"]["json_schema"]["strict"] is strict
    assert DIAGNOSTIC_PAGE in body["messages"][-1]["content"]              # only the synthetic page is sent
    assert call_records() == before                                        # nothing written to the database
    assert_no_secrets_or_content(output)
    assert_no_secrets_or_content(caplog.text)


def test_groq_rate_limit_headers_are_reported_and_gemini_says_none():
    transport, _ = responder(mock_completion("groq", "m", good_diagnostic_output()))
    _, output = run_cli(["--provider", "groq", "--confirm-live"], transport)
    assert "requests/day limit=1000" in output and "tokens/min limit=8000" in output
    assert "tokens/min remaining=7800" in output and "requests reset (s)=86.4" in output
    transport, _ = responder(mock_completion("gemini", "m", good_diagnostic_output()))
    _, output = run_cli(["--provider", "gemini", "--confirm-live"], transport)
    assert "rate limits: not reported by this provider" in output


def test_missing_usage_is_reported_as_not_reported():
    transport, _ = responder(mock_completion("gemini", "m", good_diagnostic_output(), usage=False))
    code, output = run_cli(["--provider", "gemini", "--confirm-live"], transport)
    assert code == 0 and "input=not reported, output=not reported" in output


# --- Failures: still exactly one request (no retry, no repair) ---------------------------------------------


@pytest.mark.parametrize("provider, failure, code_text", [
    ("groq", httpx.Response(429, headers={"retry-after": "1", "x-ratelimit-limit-tokens": "8000"},
                            json={"error": {"type": "rate_limit"}}), "AI_RATE_LIMITED (HTTP 429 rate_limit)"),
    ("groq", httpx.Response(498, json={"error": {}}), "AI_PROVIDER_ERROR"),            # retry-safe in the app
    ("groq", httpx.ConnectError("refused"), "AI_PROVIDER_UNREACHABLE"),               # retry-safe in the app
    ("gemini", httpx.Response(503, json={"error": {"status": "UNAVAILABLE"}}), "AI_PROVIDER_ERROR"),
    ("gemini", httpx.Response(401, json={"error": {"status": "UNAUTHENTICATED"}}), "HTTP 401 UNAUTHENTICATED"),
    ("gemini", httpx.Response(404, json={"error": {"status": "NOT_FOUND"}}), "AI_MODEL_UNAVAILABLE"),
])
def test_a_failed_request_is_never_retried(provider, failure, code_text):
    good = mock_completion(provider, "m", good_diagnostic_output())
    transport, seen = responder(failure, good)
    code, output = run_cli(["--provider", provider, "--confirm-live"], transport)
    assert code == 1 and "FAIL" in output and code_text in output
    assert "sent once" in output and "validation: not reached" in output
    assert len(seen) == 1                                                  # the good reply is never fetched


def test_rate_limit_headers_are_reported_on_a_429_too():
    failure = httpx.Response(429, headers={"x-ratelimit-limit-tokens": "8000",
                                           "x-ratelimit-remaining-tokens": "0"}, json={"error": {}})
    transport, _ = responder(failure)
    _, output = run_cli(["--provider", "groq", "--confirm-live"], transport)
    assert "tokens/min limit=8000" in output and "tokens/min remaining=0" in output


def test_provider_error_messages_are_never_echoed():
    """A provider's error MESSAGE may quote the request; only the status and a short type are shown."""
    leaky = httpx.Response(400, json={"error": {"type": "invalid_request_error",
                                                "message": f"bad input: {DIAGNOSTIC_PAGE}"}})
    transport, _ = responder(leaky)
    code, output = run_cli(["--provider", "groq", "--confirm-live"], transport)
    assert code == 1 and "HTTP 400 invalid_request_error" in output
    assert_no_secrets_or_content(output)


@pytest.mark.parametrize("content, finish, expected", [
    ("this is not JSON", "stop", "did not match the schema"),
    (json.dumps({"items": [{"question": QUESTION, "evidence": [], "extra": 1}]}), "stop", "did not match the schema"),
    (json.dumps({"items": [{"question": QUESTION, "note": None, "evidence": [
        {"source": "D1", "page_number": 1, "quote": "an invented sentence that is not on the page",
         "start_offset": None, "end_offset": None}]}]}), "stop", "failed ("),
    ('{"items": [', "length", "cut off at the token limit"),
    ("", "content_filter", "content filter"),
])
def test_an_invalid_response_fails_validation_without_a_repair_request(content, finish, expected):
    transport, seen = responder(mock_completion("groq", "m", content, finish_reason=finish),
                                mock_completion("groq", "m", good_diagnostic_output()))
    code, output = run_cli(["--provider", "groq", "--confirm-live"], transport)
    assert code == 1 and output.splitlines()[1].startswith("FAIL")
    assert "validation: failed" in output and expected in output
    assert "latency:" in output and "input=120, output=40" in output        # metadata still reported
    assert len(seen) == 1                                                  # no repair request
    assert_no_secrets_or_content(output)


def test_tool_calls_fail_validation():
    body = {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [{"id": "t"}]}}]}
    transport, seen = responder(httpx.Response(200, json=body))
    code, output = run_cli(["--provider", "groq", "--confirm-live"], transport)
    assert code == 1 and "tool calls" in output and len(seen) == 1


# --- It changes nothing about the application's AI configuration ---------------------------------------------


def test_ai_enabled_and_the_privacy_profile_are_untouched(monkeypatch):
    import os
    from backend.config import settings
    before = (settings.ai_enabled, settings.data_policy_profile, os.environ.get("AI_ENABLED"))
    transport, _ = responder(mock_completion("groq", "m", good_diagnostic_output()))
    run_cli(["--provider", "groq", "--confirm-live"], transport)
    assert (settings.ai_enabled, settings.data_policy_profile, os.environ.get("AI_ENABLED")) == before
    assert settings.ai_enabled is False


# --- Safe error details (after the first real Groq run printed a bare AI_PROVIDER_ERROR) ----------------


def gzipped(status, payload, headers=None):
    import gzip
    return httpx.Response(status, content=gzip.compress(json.dumps(payload).encode()),
                          headers={"content-encoding": "gzip", "content-type": "application/json", **(headers or {})})


def test_a_gzip_compressed_reply_passes():
    """The real failure: Groq's compressed JSON was decoded twice and reported as AI_PROVIDER_ERROR."""
    reply = json.loads(mock_completion("groq", "m", good_diagnostic_output()).content)
    transport, seen = responder(gzipped(200, reply, {"x-ratelimit-limit-tokens": "8000"}))
    code, output = run_cli(["--provider", "groq", "--confirm-live"], transport)
    assert code == 0 and "validation: passed" in output and "tokens/min limit=8000" in output
    assert len(seen) == 1


def test_a_gzip_compressed_error_shows_its_status_type_and_code():
    failure = gzipped(400, {"error": {"type": "invalid_request_error", "code": "model_decommissioned",
                                      "message": f"rejected: {DIAGNOSTIC_PAGE}"}})
    transport, _ = responder(failure)
    code, output = run_cli(["--provider", "groq", "--confirm-live"], transport)
    assert code == 1 and "HTTP 400 invalid_request_error code=model_decommissioned" in output
    assert "reached the provider: yes" in output
    assert_no_secrets_or_content(output)


@pytest.mark.parametrize("failure, shown, reached", [
    (httpx.RemoteProtocolError("peer closed SECRET"), "AI_PROVIDER_ERROR (RemoteProtocolError)", "possibly"),
    (httpx.ConnectError("SECRET host"), "AI_PROVIDER_UNREACHABLE (ConnectError)", "no"),
    (httpx.ReadTimeout("SECRET"), "AI_TIMEOUT (ReadTimeout)", "possibly"),
    (httpx.Response(307, headers={"location": "https://elsewhere.example/SECRET"}),
     "AI_PROVIDER_ERROR (redirect refused (307))", "yes"),
    (httpx.Response(200, content=b"<html>SECRET</html>"), "AI_PROVIDER_ERROR (malformed response body)", "yes"),
])
def test_non_http_failures_show_a_safe_reason_and_whether_the_request_arrived(failure, shown, reached):
    transport, seen = responder(failure)
    code, output = run_cli(["--provider", "groq", "--confirm-live"], transport)
    assert code == 1 and shown in output and f"reached the provider: {reached}" in output
    assert "SECRET" not in output and "elsewhere.example" not in output and len(seen) == 1


@pytest.mark.parametrize("detail, shown", [
    ("HTTP 401 invalid_api_key", " (HTTP 401 invalid_api_key)"),
    ("HTTP 404 invalid_request_error code=model_not_found", " (HTTP 404 invalid_request_error code=model_not_found)"),
    ("DecodingError", " (DecodingError)"),
    ("attempt deadline exceeded", " (attempt deadline exceeded)"),
    ("bad input: the participants of my study were", ""),          # anything else: never shown
    ("HTTP 400 type extra words", ""),
    ("Error with spaces", ""),
    ("", ""),
])
def test_only_allow_listed_detail_shapes_are_ever_shown(detail, shown):
    from backend.ai import errors
    assert livecheck._safe_detail(errors.ProviderUnavailableError(detail)) == shown


# --- Gemini 3.5 Flash-Lite: the default Gemini entry (2.5 is limited to earlier users) -------------------

GEMINI_35 = "gemini-free/gemini-3.5-flash-lite"
GEMINI_25 = "gemini-free/gemini-2.5-flash-lite"


def test_gemini_35_flash_lite_is_the_default_gemini_model_and_groq_is_unchanged():
    assert livecheck.default_model_key(CATALOG, "gemini") == GEMINI_35
    assert livecheck.default_model_key(CATALOG, "groq") == "groq-free/gpt-oss-120b"
    assert GEMINI_25 in CATALOG.models                                     # kept for existing users


def test_gemini_35_flash_lite_catalog_entry():
    model = CATALOG.models[GEMINI_35]
    assert (model.destination, model.provider_model) == ("gemini_free", "gemini-3.5-flash-lite")
    assert model.context_window_tokens == 128_000 and model.max_output_tokens == 8192
    assert model.structured_output == "json_schema" and model.supports_system_role
    assert model.supports_temperature is False and model.supports_seed is False
    assert model.request_options == {}                                    # never reasoning_effort "none"
    assert model.timeout_seconds == 120 and model.capability_source == "documentation"
    limits = model.rate_limits
    assert (limits.rpm, limits.tpm, limits.rpd, limits.tpd) == ("unknown",) * 4   # until AI Studio values
    assert (limits.daily_reset, limits.daily_reset_tz) == ("provider_calendar", "America/Los_Angeles")
    # Same destination, so the same privacy facts, profiles and consent rules apply as before.
    assert CATALOG.models[GEMINI_25].destination == model.destination


def test_the_gemini_35_request_omits_temperature_and_reasoning_effort():
    transport, seen = responder(mock_completion("gemini", "gemini-3.5-flash-lite", good_diagnostic_output()))
    code, output = run_cli(["--provider", "gemini", "--confirm-live"], transport)
    assert code == 0 and f"model={GEMINI_35} (gemini-3.5-flash-lite)" in output
    body = json.loads(seen[0].content)
    assert body["model"] == "gemini-3.5-flash-lite"
    assert "temperature" not in body and "reasoning_effort" not in body
    assert set(body) == {"model", "messages", "max_tokens", "response_format"}
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is False
    assert seen[0].url.path == "/v1beta/openai/chat/completions"


def test_the_kept_gemini_25_entry_still_sends_its_own_settings():
    transport, seen = responder(mock_completion("gemini", "gemini-2.5-flash-lite", good_diagnostic_output()))
    code, _ = run_cli(["--provider", "gemini", "--model", GEMINI_25, "--confirm-live"], transport)
    body = json.loads(seen[0].content)
    assert code == 0 and body["model"] == "gemini-2.5-flash-lite"
    assert body["reasoning_effort"] == "none" and "temperature" in body


# --- Grounding failures name their reason (the first live Gemini 3.5 run printed only AI_GROUNDING_FAILED) --

GOOD_QUOTE = "surveyed forty imaginary participants using an invented questionnaire"
GOOD_START = DIAGNOSTIC_PAGE.index(GOOD_QUOTE)


def evidence_reply(*evidence, question=QUESTION):
    return json.dumps({"items": [{"question": question, "note": None, "evidence": [
        {"source": "D1", "page_number": 1, "start_offset": None, "end_offset": None, **e} for e in evidence]}]})


@pytest.mark.parametrize("evidence, reason", [
    ({"quote": GOOD_QUOTE, "start_offset": GOOD_START + 3, "end_offset": GOOD_START + 3 + len(GOOD_QUOTE)},
     "offsets_do_not_match_quote"),
    ({"quote": GOOD_QUOTE, "start_offset": 0, "end_offset": len(GOOD_QUOTE)}, "offsets_do_not_match_quote"),
    ({"quote": "forty imaginary participants"}, "quote_too_short"),
    ({"quote": "surveyed 40 imaginary participants using an invented questionnaire"}, "quote_not_found_on_page"),
    ({"quote": GOOD_QUOTE, "page_number": 2}, "page_not_supplied"),
    ({"quote": GOOD_QUOTE, "source": "D2"}, "page_not_supplied"),
])
def test_a_grounding_failure_reports_its_reason_code_but_never_the_quote(evidence, reason):
    transport, seen = responder(mock_completion("gemini", "gemini-3.5-flash-lite", evidence_reply(evidence)))
    code, output = run_cli(["--provider", "gemini", "--confirm-live"], transport)
    assert code == 1 and len(seen) == 1
    # The item's only quote failed, so the rules also record the consequence no_thesis_evidence.
    assert f"validation: failed (AI_GROUNDING_FAILED: 0 of 1 item(s) grounded; no_thesis_evidence, {reason})" in output
    assert "surveyed" not in output and "imaginary" not in output and "40" not in output.split("tokens")[0]
    assert_no_secrets_or_content(output)


def test_a_citation_in_the_question_is_named():
    reply = evidence_reply({"quote": GOOD_QUOTE}, question="Why did Smith et al. (2019) survey imaginary people here?")
    transport, _ = responder(mock_completion("gemini", "m", reply))
    _, output = run_cli(["--provider", "gemini", "--confirm-live"], transport)
    assert "AI_GROUNDING_FAILED: 0 of 1 item(s) grounded; citation_in_free_text" in output
    assert "Smith" not in output


def test_several_reasons_are_listed_once_each_in_order():
    reply = evidence_reply({"quote": "forty imaginary participants"},
                           {"quote": GOOD_QUOTE, "start_offset": 1, "end_offset": 9})
    transport, _ = responder(mock_completion("gemini", "m", reply))
    _, output = run_cli(["--provider", "gemini", "--confirm-live"], transport)
    assert "grounded; no_thesis_evidence, offsets_do_not_match_quote, quote_too_short)" in output


@pytest.mark.parametrize("evidence", [
    {"quote": GOOD_QUOTE},                                                            # offsets left null
    {"quote": GOOD_QUOTE, "start_offset": GOOD_START, "end_offset": GOOD_START + len(GOOD_QUOTE)},  # exact
])
def test_strict_grounding_still_accepts_only_exact_quotes(evidence):
    transport, _ = responder(mock_completion("gemini", "m", evidence_reply(evidence)))
    code, output = run_cli(["--provider", "gemini", "--confirm-live"], transport)
    assert code == 0 and "1 quote(s) located" in output


def test_only_known_reason_codes_are_ever_printed():
    from backend.ai import errors
    unknown = errors.AIGroundingFailedError("only 0 grounded item(s); 1 required; dropped: some new reason")
    assert livecheck._grounding_reasons(unknown) == ""
    known = errors.AIGroundingFailedError("only 0 grounded item(s); 1 required; dropped: quote_too_short")
    assert livecheck._grounding_reasons(known) == "quote_too_short"
