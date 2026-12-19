"""
One adapter for every provider that exposes an OpenAI-compatible
`chat/completions` endpoint (Groq, Gemini's compatibility layer, Ollama).
Provider differences are configuration (config/ai.toml `[providers.*]`):
base URL, auth, the name of the output-token field, which statuses are
documented rejections, and how rate-limit headers are read.

Guarantees:
  * sends exactly the AIRequest: no tools, no extra context, only
    allow-listed options;
  * never logs or reports request/response content or the API key;
  * classifies every failure by whether the request may already have been
    processed (see backend/ai/errors.py), so only certain rejections are
    ever retried;
  * bounds the total duration of an attempt (see backend/ai/timeouts.py):
    httpx timeouts are per network operation, so a server trickling bytes
    could otherwise keep one attempt alive indefinitely.

The HTTP transport can be injected; tests and `selfcheck --mock` use
httpx.MockTransport, so nothing touches the network.
"""

import re
import time

import httpx

from backend.ai import errors
from backend.ai.credentials import is_loopback_url
from backend.ai.timeouts import CONNECT_TIMEOUT, POOL_TIMEOUT, WRITE_TIMEOUT, nominal_attempt_budget
from backend.ai.types import AIRequest, AIResponse, RateLimitInfo, Usage
from backend.shared.ai_catalog import ProviderConfig

_DURATION = re.compile(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m(?!s))?(?:(\d+(?:\.\d+)?)s)?(?:(\d+(?:\.\d+)?)ms)?$")
_DECODED_BODY_HEADERS = {"content-encoding", "content-length", "transfer-encoding"}
_SAFE_TOKEN = re.compile(r"[^A-Za-z0-9_.\-]")
_QUOTA_WORDS = ("per day", "daily", "quota", "exceeded your current quota", "resource_exhausted")


def parse_duration(value: str | None) -> float | None:
    """Groq-style durations: '7.66s', '2m59.56s', '1h2m', '120ms'; or plain seconds."""
    if not value:
        return None
    value = value.strip()
    try:
        return float(value)
    except ValueError:
        pass
    match = _DURATION.match(value)
    if not match or not any(match.groups()):
        return None
    hours, minutes, seconds, millis = (float(g) if g else 0.0 for g in match.groups())
    return hours * 3600 + minutes * 60 + seconds + millis / 1000


def _int(value: str | None) -> int | None:
    try:
        return int(float(value)) if value is not None else None
    except ValueError:
        return None


def parse_rate_limit_headers(dialect: str, headers: httpx.Headers) -> RateLimitInfo | None:
    if dialect != "groq":
        return None
    # Groq documents: *-requests refer to Requests Per Day, *-tokens to Tokens Per Minute.
    info = RateLimitInfo(
        limit_requests_day=_int(headers.get("x-ratelimit-limit-requests")),
        remaining_requests_day=_int(headers.get("x-ratelimit-remaining-requests")),
        reset_requests_seconds=parse_duration(headers.get("x-ratelimit-reset-requests")),
        limit_tokens_minute=_int(headers.get("x-ratelimit-limit-tokens")),
        remaining_tokens_minute=_int(headers.get("x-ratelimit-remaining-tokens")),
        reset_tokens_seconds=parse_duration(headers.get("x-ratelimit-reset-tokens")),
    )
    return info if any(getattr(info, name) is not None for name in info.__dataclass_fields__) else None


def _retry_after(headers: httpx.Headers) -> float | None:
    value = headers.get("retry-after")
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None   # HTTP-date form: treated as unknown, so no automatic retry


def _error_type(response: httpx.Response) -> str:
    """
    A short error type/status string for diagnostics, never message content:
    the provider's error type (or status), plus its machine-readable error
    `code` when that differs (e.g. "invalid_request_error code=model_not_found").
    Both are reduced to [A-Za-z0-9_.-] and 40 characters; the free-text
    `message`, which may quote the request, is never read.
    """
    try:
        body = response.json()
    except ValueError:
        return "unparseable"
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        kind = _SAFE_TOKEN.sub("", str(error.get("type") or error.get("status") or error.get("code")
                                       or "error"))[:40] or "error"
        code = _SAFE_TOKEN.sub("", str(error.get("code") or ""))[:40]
        return f"{kind} code={code}" if code and code != kind else kind
    if isinstance(body, list) and body and isinstance(body[0], dict):
        return _error_type_from_dict(body[0])
    return "error"


def _error_type_from_dict(item: dict) -> str:
    error = item.get("error", {}) if isinstance(item.get("error"), dict) else {}
    return re.sub(r"[^A-Za-z0-9_.\-]", "", str(error.get("status") or "error"))[:40]


def _looks_like_quota(response: httpx.Response) -> bool:
    try:
        text = response.text.lower()
    except Exception:
        return False
    return any(word in text for word in _QUOTA_WORDS) and "per minute" not in text


class _DeadlineExceeded(Exception):
    """The attempt's overall deadline passed while the response was arriving."""


class OpenAICompatibleProvider:
    def __init__(self, *, name: str, config: ProviderConfig, base_url: str,
                 api_key: str | None, transport: httpx.BaseTransport | None = None,
                 clock=time.monotonic):
        self.name = name
        self.config = config
        self._clock = clock
        headers = {"Content-Type": "application/json"}
        if config.auth == "bearer" and api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        # A literal loopback endpoint (local Ollama) must stay on this
        # machine: trust_env=False ignores HTTP(S)_PROXY / ALL_PROXY, .netrc
        # and similar environment settings, so no proxy can relay the request.
        # Redirects are never followed, for any provider (see generate()).
        self.local_only = is_loopback_url(base_url)
        self._client = httpx.Client(base_url=base_url, headers=headers, transport=transport,
                                    follow_redirects=False, trust_env=not self.local_only)
        self.uses_injected_transport = transport is not None

    def close(self) -> None:
        self._client.close()

    # --- request -----------------------------------------------------------

    def build_body(self, request: AIRequest) -> dict:
        body = {
            "model": request.model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            self.config.max_tokens_field: request.max_output_tokens,
        }
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if request.response_format in ("json_schema_strict", "json_schema") and request.json_schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "thesisguard_output",
                    "schema": request.json_schema,
                    "strict": request.response_format == "json_schema_strict",
                },
            }
        elif request.response_format == "json_object":
            body["response_format"] = {"type": "json_object"}
        body.update(request.options)
        return body

    # --- call --------------------------------------------------------------

    def generate(self, request: AIRequest) -> AIResponse:
        timeout = httpx.Timeout(connect=CONNECT_TIMEOUT, read=request.timeout_seconds,
                                write=WRITE_TIMEOUT, pool=POOL_TIMEOUT)
        deadline = self._clock() + nominal_attempt_budget(request.timeout_seconds)
        try:
            response = self._receive(request, timeout, deadline)
        except _DeadlineExceeded:
            # Sent, and possibly processed: ambiguous, never retried.
            raise errors.ProviderTimeoutError("attempt deadline exceeded") from None
        except (httpx.ConnectTimeout, httpx.ConnectError, httpx.PoolTimeout) as error:
            # The request never left this machine: certainly not processed.
            raise errors.ProviderConnectionError(type(error).__name__) from None
        except (httpx.ReadTimeout, httpx.WriteTimeout) as error:
            # Some or all of the request may have arrived; never retried.
            raise errors.ProviderTimeoutError(type(error).__name__) from None
        except httpx.HTTPError as error:
            # Broken connection after sending, protocol errors: ambiguous.
            raise errors.ProviderUnavailableError(type(error).__name__, transmitted="assumed") from None

        if 300 <= response.status_code < 400:
            # A redirect is never followed (it could point anywhere). The
            # request did reach the server, so it counts as transmitted.
            raise errors.ProviderUnavailableError(f"redirect refused ({response.status_code})")
        if self.local_only and not is_loopback_url(str(response.request.url)):
            raise errors.ProviderUnavailableError("response from a non-loopback address refused")
        rate_limits = parse_rate_limit_headers(self.config.rate_limit_headers, response.headers)
        if response.status_code >= 400:
            raise self._map_error(response, rate_limits)
        return self._parse(response, request, rate_limits)

    def _receive(self, request: AIRequest, timeout: httpx.Timeout, deadline: float) -> httpx.Response:
        """
        Send, then read the response in chunks, checking the overall deadline
        after each one. Returns an ordinary, fully read response.
        """
        with self._client.stream("POST", "chat/completions", json=self.build_body(request),
                                 timeout=timeout) as streamed:
            if self._clock() > deadline:
                raise _DeadlineExceeded()
            chunks = []
            for chunk in streamed.iter_bytes():
                chunks.append(chunk)
                if self._clock() > deadline:
                    raise _DeadlineExceeded()
            # iter_bytes() has ALREADY decompressed the body (gzip/deflate). The
            # rebuilt response must not carry the original Content-Encoding, or
            # httpx would decompress the same bytes again and fail with a
            # DecodingError (the first real Groq diagnostic). Content-Length
            # described the compressed size, so it goes too (httpx sets it anew).
            headers = [(name, value) for name, value in streamed.headers.multi_items()
                       if name.lower() not in _DECODED_BODY_HEADERS]
            return httpx.Response(streamed.status_code, headers=headers,
                                  content=b"".join(chunks), request=streamed.request)

    def _map_error(self, response: httpx.Response, rate_limits) -> errors.AIError:
        status = response.status_code
        detail = f"HTTP {status} {_error_type(response)}"
        common = {"rate_limits": rate_limits}

        if status in (401, 403):
            return errors.ProviderAuthError(detail, **common)
        if status == 402:
            return errors.ProviderQuotaExhaustedError(detail, **common)
        if status == 404:
            # chat/completions exists on every OpenAI-compatible server, so a 404
            # means the requested MODEL is unknown there (Ollama: not pulled).
            return errors.ProviderModelNotFoundError(detail, **common)
        if status == 413:
            return errors.AIContextTooLongError(detail, **common)
        if status == 429:
            if _looks_like_quota(response):
                return errors.ProviderQuotaExhaustedError(detail, **common)
            return errors.ProviderRateLimitError(detail, retry_after=_retry_after(response.headers), **common)
        if status in self.config.retry_safe_statuses:
            # Documented by this provider as a rejection before processing.
            return errors.ProviderUnavailableError(detail, retry_safe=True, **common)
        if status >= 500:
            return errors.ProviderUnavailableError(detail, retry_safe=False, **common)
        return errors.ProviderBadRequestError(detail, **common)

    def _parse(self, response: httpx.Response, request: AIRequest, rate_limits) -> AIResponse:
        try:
            body = response.json()
            choice = body["choices"][0]
            message = choice.get("message") or {}
        except (ValueError, KeyError, IndexError, TypeError):
            raise errors.ProviderUnavailableError("malformed response body", rate_limits=rate_limits) from None

        usage = body.get("usage") or {}
        return AIResponse(
            text=message.get("content") or "",
            model=body.get("model") or request.model,
            usage=Usage(
                input_tokens=usage.get("prompt_tokens") if isinstance(usage, dict) else None,
                output_tokens=usage.get("completion_tokens") if isinstance(usage, dict) else None,
            ),
            finish_reason=str(choice.get("finish_reason") or "stop"),
            tool_calls=bool(message.get("tool_calls") or message.get("function_call")),
            rate_limits=rate_limits,
        )
