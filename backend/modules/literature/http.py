"""
The literature HTTP client: one request at a time, to the two allowed hosts
only, paced, size-limited, with a hard per-search request cap.

What a request can contain: the endpoint path, the APPROVED query string,
paging/selection parameters, (Crossref only, if an admin configured it) the
admin contact as `mailto`, and (OpenAlex only, if configured) the optional
OpenAlex API key as `api_key`. Nothing else: no cookies, no student data.
Redirects are refused (they could point anywhere).

The OpenAlex key, like the AI provider keys, is read from the process
environment first and then `.env` (OPENALEX_API_KEY) when a client is built;
it is never a Settings field, never logged, never in an error code and never
sent to Crossref. Basic OpenAlex use needs no key.

Failures carry a content-free code; the log names only that code and the
exception CLASS (never its message, the URL, the query or a response body).
"""

import json
import logging
import re
import time
from collections.abc import Callable, Mapping

import httpx

from backend.ai.credentials import credential_environment

from backend.modules.literature.sources import (
    MAX_RESPONSE_BYTES, MAX_RETRY_AFTER_SECONDS, SOURCES, TIMEOUT_SECONDS, USER_AGENT, Source)

logger = logging.getLogger(__name__)

# iter_bytes() yields the DECODED body. A response rebuilt from it must not keep
# these headers, or httpx decodes the body a second time (a gzip reply then failed
# as a DecodingError, which was reported as "connection_failed").
_DECODED_BODY_HEADERS = {"content-encoding", "content-length", "transfer-encoding"}

# Exception class -> content-free code. Order matters: subclasses first
# (ProxyError and ConnectError are both TransportErrors; timeouts are handled before).
_ERROR_CODES: tuple[tuple[type[Exception], str], ...] = (
    (httpx.DecodingError, "decoding_failed"),
    (httpx.ProxyError, "proxy_error"),
    (httpx.ConnectError, "connect_failed"),           # DNS, refused, TLS handshake
    (httpx.ReadError, "network_error"),               # e.g. connection reset while reading
    (httpx.WriteError, "network_error"),
    (httpx.RemoteProtocolError, "protocol_error"),
)


# Request kinds (clients.py passes one with each request). Searches and Crossref's retraction
# filter are LIST queries, paced by the stricter list-query interval; DOI lookups are single records.
LIST_KINDS = frozenset({"search", "retraction_check"})
MAX_TRACE = 100
# Rate-limit headers whose NUMERIC value may be traced (Crossref documents x-rate-limit-* and
# x-concurrency-limit; others use x-ratelimit-*). Only a leading number is kept, never the text.
RATE_LIMIT_HEADERS = ("x-rate-limit-limit", "x-rate-limit-interval", "x-concurrency-limit",
                      "x-ratelimit-limit", "x-ratelimit-remaining", "x-ratelimit-reset")
_NUMBER = re.compile(r"^\d+(?:\.\d+)?")

OPENALEX_KEY_ENV = "OPENALEX_API_KEY"
_KEY_SHAPE = re.compile(r"^[A-Za-z0-9_\-]{8,200}$")


def openalex_api_key(environ: Mapping[str, str] | None = None) -> str | None:
    """The optional OpenAlex key, or None. A malformed value is not sent (and never echoed)."""
    value = ((credential_environment() if environ is None else environ).get(OPENALEX_KEY_ENV) or "").strip()
    if not value:
        return None
    if not _KEY_SHAPE.match(value):
        logger.warning("%s is set but malformed (only letters, digits, '-' and '_'); it is not sent.",
                       OPENALEX_KEY_ENV)
        return None
    return value


def error_code(exc: httpx.HTTPError) -> str:
    if isinstance(exc, httpx.TimeoutException):
        return "timeout"
    return next((code for cls, code in _ERROR_CODES if isinstance(exc, cls)), "connection_failed")


class LiteratureSourceError(Exception):
    """A literature request failed; `code` is a short, content-free reason."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class LiteratureClient:
    def __init__(self, *, contact_email: str | None, max_requests: int,
                 transport: httpx.BaseTransport | None = None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
                 stopping: Callable[[], bool] | None = None, openalex_api_key: str | None = None):
        self.contact_email = contact_email
        self._openalex_api_key = openalex_api_key           # private: never logged or printed
        self.uses_openalex_key = bool(openalex_api_key)
        self.max_requests = max_requests
        self.requests_made = 0
        self.sleep, self.clock = sleep, clock
        self.stopping = stopping or (lambda: False)
        self._last: dict[str, float] = {}
        # Per-request diagnostics, in memory only (never stored in the database): source, request
        # kind, HTTP status, Retry-After and numeric rate-limit header values, elapsed time.
        self.trace: list[dict] = []
        self._client = httpx.Client(transport=transport, follow_redirects=False, timeout=TIMEOUT_SECONDS,
                                    headers={"User-Agent": USER_AGENT, "Accept": "application/json"})

    def close(self) -> None:
        self._client.close()

    def interval(self, source: Source, kind: str) -> float:
        """Seconds between the END of the previous reply and the next request to this source."""
        contact = bool(self.contact_email) and source.name == "crossref"
        if kind in LIST_KINDS:                         # list queries: the stricter documented limit
            return source.min_query_interval_with_contact if contact else source.min_query_interval_seconds
        return source.min_interval_with_contact if contact else source.min_interval_seconds

    def _pace(self, source: Source, kind: str) -> None:
        last = self._last.get(source.name)
        if last is not None:
            wait = self.interval(source, kind) - (self.clock() - last)
            if wait > 0:
                self.sleep(wait)

    def _record(self, source: Source, kind: str, started: float, response: httpx.Response | None,
                code: str | None) -> None:
        """One content-free trace entry: no URL, DOI, query, key, contact, header text or body."""
        if len(self.trace) >= MAX_TRACE:
            return
        entry = {"source": source.name, "kind": kind, "status": response.status_code if response else None,
                 "error": code, "elapsed_ms": int((self.clock() - started) * 1000)}
        if response is not None:
            entry["retry_after"] = _retry_after(response)
            limits = {name: _leading_number(response.headers.get(name)) for name in RATE_LIMIT_HEADERS}
            entry["rate_limit"] = {name: value for name, value in limits.items() if value is not None}
        self.trace.append(entry)

    def get(self, source_name: str, path: str, params: dict, kind: str = "request") -> dict:
        source = SOURCES[source_name]
        params = dict(params)
        if source.name == "crossref" and self.contact_email:
            params["mailto"] = self.contact_email          # admin contact, Crossref polite pool only
        if source.name == "openalex" and self._openalex_api_key:
            params["api_key"] = self._openalex_api_key     # optional OpenAlex key, OpenAlex only
        for attempt in (1, 2):
            if self.stopping():
                raise LiteratureSourceError("stopped")
            if self.requests_made >= self.max_requests:
                raise LiteratureSourceError("request_cap_reached")
            self._pace(source, kind)
            self.requests_made += 1
            started = self.clock()
            try:
                response = self._send(source, path, params)
            except LiteratureSourceError as error:
                self._record(source, kind, started, None, error.code)
                raise
            finally:
                self._last[source.name] = self.clock()     # pacing counts from the END of this reply
            self._record(source, kind, started, response, None)
            if response.status_code == 429 and attempt == 1:
                retry_after = _retry_after(response)
                if retry_after is not None and retry_after <= MAX_RETRY_AFTER_SECONDS:
                    self.sleep(retry_after)
                    continue
            return self._decode(response)
        raise LiteratureSourceError("rate_limited")

    def _send(self, source: Source, path: str, params: dict) -> httpx.Response:
        url = f"{source.base_url}{path}"
        try:
            with self._client.stream("GET", url, params=params) as response:
                if response.url.host != source.host:
                    raise LiteratureSourceError("unexpected_host")
                body = b""
                for chunk in response.iter_bytes():
                    body += chunk
                    if len(body) > MAX_RESPONSE_BYTES:
                        raise LiteratureSourceError("response_too_large")
                headers = [(name, value) for name, value in response.headers.multi_items()
                           if name.lower() not in _DECODED_BODY_HEADERS]
                return httpx.Response(response.status_code, headers=headers, content=body,
                                      request=response.request)
        except LiteratureSourceError:
            raise
        except httpx.HTTPError as exc:
            code = error_code(exc)
            logger.info("Literature request to %s failed: %s (%s).", source.name, code, type(exc).__name__)
            raise LiteratureSourceError(code) from None

    @staticmethod
    def _decode(response: httpx.Response) -> dict:
        status = response.status_code
        if 300 <= status < 400:
            raise LiteratureSourceError("redirect_refused")
        if status == 404:
            return {}
        if status == 429:
            raise LiteratureSourceError("rate_limited")
        if status in (401, 403):
            raise LiteratureSourceError("access_refused")
        if status >= 400:
            raise LiteratureSourceError(f"http_{status}")
        try:
            data = json.loads(response.content)
        except ValueError:
            raise LiteratureSourceError("invalid_json") from None
        if not isinstance(data, dict):
            raise LiteratureSourceError("invalid_json")
        return data


def _leading_number(value: str | None) -> float | None:
    """'50' -> 50.0, '1s' -> 1.0; anything else (or a missing header) -> None. Never the raw text."""
    match = _NUMBER.match((value or "").strip())
    return float(match.group(0)) if match else None


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("Retry-After")
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:
        return None
