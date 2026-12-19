"""
HTTP-level safeguards (security hardening, 2026-12-04).

* BodySizeLimitMiddleware: refuses request bodies larger than the biggest upload
  ThesisGuard accepts, BEFORE they are read. Without it, Starlette would first save
  a multi-gigabyte upload to a temporary file and only then reach our size check.
  It checks the Content-Length header and also counts the bytes as they arrive
  (a client can omit or lie about Content-Length).
* SecurityHeadersMiddleware: standard response headers that tell browsers not to
  guess content types, not to show ThesisGuard inside other sites' frames, and not
  to leak URLs in the Referer header.

Both are plain ASGI middleware: they wrap the app and see every request.
"""

import json

from backend.config import settings

MB = 1024 * 1024
# Room for the multipart envelope (boundaries, headers) around the file itself.
MULTIPART_OVERHEAD = 1 * MB


def max_request_bytes() -> int:
    """The largest body any endpoint needs: the bigger of the PDF and audio limits."""
    return max(settings.max_upload_size_mb, settings.voice_max_upload_mb) * MB + MULTIPART_OVERHEAD


class _BodyTooLarge(Exception):
    pass


async def _send_too_large(send) -> None:
    body = json.dumps({"error": {
        "code": "REQUEST_TOO_LARGE",
        "message": "The request is larger than this server accepts.",
    }}).encode()
    await send({"type": "http.response.start", "status": 413,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode()),
                            (b"connection", b"close")]})
    await send({"type": "http.response.body", "body": body})


class BodySizeLimitMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        limit = max_request_bytes()
        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    declared = int(value)
                except ValueError:
                    declared = limit + 1
                if declared > limit:
                    await _send_too_large(send)
                    return

        received = 0
        response_started = False

        async def counting_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise _BodyTooLarge()
            return message

        async def tracking_send(message):
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, counting_receive, tracking_send)
        except _BodyTooLarge:
            if not response_started:
                await _send_too_large(send)


# The interactive API docs load scripts and styles from a CDN, so they get no CSP.
_DOCS_PATHS = ("/docs", "/redoc", "/openapi.json")
_HEADERS = [
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"cross-origin-resource-policy", b"same-origin"),
]
_API_CSP = (b"content-security-policy", b"default-src 'none'; frame-ancestors 'none'")


class SecurityHeadersMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        extra = list(_HEADERS)
        if not path.startswith(_DOCS_PATHS):
            extra.append(_API_CSP)

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                existing = {name.lower() for name, _ in message.get("headers", [])}
                message["headers"] = list(message.get("headers", [])) + [
                    (name, value) for name, value in extra if name not in existing]
            await send(message)

        await self.app(scope, receive, send_with_headers)
