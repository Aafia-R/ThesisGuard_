"""
Privacy-safe access logs: never record query strings.

uvicorn writes one access-log line per request through the "uvicorn.access"
logger:

    access_logger.info('%s - "%s %s HTTP/%s" %d',
                       client_addr, method, path_with_query_string, http_version, status)

and its AccessFormatter builds the visible request line from those same
`args`. A query string can carry what a student typed (search words, for
example). This filter rewrites the third argument to the path alone, plus a
marker that a query was present, before any handler or formatter sees it.

ThesisGuard's own endpoints never take confidential input in the URL (search
uses a request body, see modules/retrieval/routes.py); this filter is the
second safeguard, for any URL. It is installed when backend.main is imported,
so it applies however uvicorn is launched (uvicorn configures its loggers
before importing the application).
"""

import logging

ACCESS_LOGGER = "uvicorn.access"
QUERY_MARKER = "?[query removed]"


class StripQueryString(logging.Filter):
    """Removes the query string from uvicorn access-log records (never drops a record)."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) >= 3 and isinstance(args[2], str) and "?" in args[2]:
            path = args[2].split("?", 1)[0]
            record.args = (*args[:2], path + QUERY_MARKER, *args[3:])
        return True


def install_access_log_filter() -> None:
    """Attach the filter to uvicorn's access logger once (idempotent)."""
    logger = logging.getLogger(ACCESS_LOGGER)
    if not any(isinstance(existing, StripQueryString) for existing in logger.filters):
        logger.addFilter(StripQueryString())
