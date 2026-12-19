"""
Converts every kind of error into ThesisGuard's single JSON error format:

    {"error": {"code": ..., "message": ..., "details": ..., "request_id": null}}

Security rule: responses and logs never contain request bodies, submitted
values (passwords!), tokens, or thesis content.
"""

import asyncio
import logging
from http import HTTPStatus

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.shared.exceptions import AppException
from backend.shared.safe_logging import describe_exception


logger = logging.getLogger(__name__)

# Codes for HTTP errors raised by the framework itself (unknown route, etc.).
HTTP_ERROR_CODES = {
    401: "NOT_AUTHENTICATED",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    405: "METHOD_NOT_ALLOWED",
}


def error_response(
    status_code: int,
    code: str,
    message: str,
    details: dict | list | None = None,
    headers: dict[str, str] | None = None
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "details": details,
                "request_id": None
            }
        },
        headers=headers
    )


async def app_exception_handler(request: Request, exc: AppException):
    """Our own, intentional errors (DOCUMENT_NOT_FOUND, INVALID_TOKEN, ...)."""
    return error_response(
        exc.status_code, exc.code, exc.message, exc.details, exc.headers
    )


async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError
):
    """
    Invalid request data (wrong types, missing fields, malformed JSON).

    FastAPI's default response includes each submitted value under "input",
    which would echo passwords back. We keep only the field location, the
    message and the error type.
    """
    details = [
        {
            "field": ".".join(str(part) for part in error.get("loc", ())),
            "message": error.get("msg", "Invalid value."),
            "type": error.get("type", "value_error"),
        }
        for error in exc.errors()
    ]

    return error_response(
        422, "VALIDATION_ERROR", "The request data is invalid.", details
    )


async def http_exception_handler(
    request: Request,
    exc: StarletteHTTPException
):
    """Framework HTTP errors such as an unknown route (404) or wrong method (405)."""
    status_code = exc.status_code

    try:
        message = HTTPStatus(status_code).phrase + "."
    except ValueError:
        message = "The request could not be completed."

    return error_response(
        status_code,
        HTTP_ERROR_CODES.get(status_code, "HTTP_ERROR"),
        message,
        headers=getattr(exc, "headers", None)
    )


def _internal_error_response() -> JSONResponse:
    return error_response(
        500,
        "INTERNAL_SERVER_ERROR",
        "An unexpected error occurred. Please try again later."
    )


async def unhandled_exception_handler(request: Request, exc: Exception):
    """
    Fallback only (normally SafeErrorMiddleware handles unexpected errors
    first). Privacy-safe log line; never a raw traceback.
    """
    logger.error("Unhandled error during %s %s: %s",
                 request.method, request.url.path, describe_exception(exc))
    return _internal_error_response()


class SafeErrorMiddleware:
    """
    Catches unexpected errors BEFORE Starlette's ServerErrorMiddleware.

    Why: ServerErrorMiddleware calls our handler and then always RE-RAISES
    the exception "so that servers can log it", and uvicorn then logs the
    full traceback, including every exception message, which may quote
    thesis text. Catching here means the exception never reaches it.

    Logged: method, path (never the query string, body or headers) and the
    privacy-safe description. The student gets the generic 500 response.
    If the response had already started, nothing more can be sent; the
    error is only logged.

    Cancellation (asyncio.CancelledError, a BaseException) is NOT handled
    as an error: it is re-raised as the very same exception object, with
    its own traceback and arguments, so asyncio/anyio cancellation works
    exactly as before. Only its chained context is hidden from traceback
    printing (__suppress_context__): if the cancellation interrupted the
    handling of another exception, that exception's message (possibly
    thesis text) would otherwise be printed by uvicorn. The interrupted
    exception, if any, is logged with the safe description instead. Other
    BaseExceptions (KeyboardInterrupt, SystemExit) pass through untouched.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def tracking_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, tracking_send)
        except Exception as exc:
            logger.error("Unhandled error during %s %s: %s",
                         scope.get("method"), scope.get("path"), describe_exception(exc))
            if not started:
                await _internal_error_response()(scope, receive, send)
        except asyncio.CancelledError as cancelled:
            interrupted = cancelled.__cause__ or (None if cancelled.__suppress_context__
                                                  else cancelled.__context__)
            logger.warning("Request cancelled during %s %s%s.", scope.get("method"), scope.get("path"),
                           f" while handling: {describe_exception(interrupted)}" if interrupted else "")
            cancelled.__cause__ = None
            cancelled.__suppress_context__ = True
            raise


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(AppException, app_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)
    app.add_middleware(SafeErrorMiddleware)
