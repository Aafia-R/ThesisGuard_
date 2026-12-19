"""
Privacy-safe descriptions of exceptions, for logs.

The problem: an exception's MESSAGE can contain data. Built-in errors quote
the values they failed on (`int('…')`, `KeyError('…')`), and SQLAlchemy
errors include the statement's parameters unless the engine hides them. In
ThesisGuard those values can be thesis text. A normal traceback
(`exc_info=...`) prints the message of the exception AND of every exception
chained to it ("The above exception was the direct cause of...").

The policy:
  * always log: the exception's type, and where it happened (file, line and
    function of the innermost frames, for each exception in the chain);
  * log a message ONLY for exception types whose messages we write
    ourselves and know to contain codes, counts and positions only
    (SAFE_MESSAGE_TYPES), and for database errors, as driver message + SQL
    statement, never parameters;
  * never log local variables (Python tracebacks don't include them; this
    module doesn't either).

Use `describe_exception(error)` instead of `exc_info=error`.
"""

import os
import traceback

# Fully qualified names, checked against the exception's class hierarchy, so
# this module needs no imports from feature modules (no import cycles).
SAFE_MESSAGE_TYPES = frozenset({
    # Our API errors, including AIError: only their fixed `code` and
    # `message` are logged, never AIError.detail (it may quote a provider).
    "backend.shared.exceptions.AppException",
    "backend.modules.documents.errors.NoExtractableTextError",
    "backend.modules.documents.content_identity.ContentIdentityError",
    "backend.modules.evidence.spans.SpanError",
    "backend.modules.retrieval.chunking.ChunkingError",
    # Startup configuration errors: written by us, naming revisions,
    # settings and catalog keys only (needed to fix the configuration).
    "backend.ai.setup.AIConfigurationError",
    "backend.shared.ai_catalog.CatalogError",
})
MAX_FRAMES = 5           # innermost frames shown per exception
MAX_CHAIN = 5            # exceptions followed through __cause__/__context__
MAX_SQL_CHARS = 300

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _qualified(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _short_path(filename: str) -> str:
    """Project-relative path, or 'site-packages/…' for libraries; never the home folder."""
    normalized = os.path.normpath(filename)
    marker = os.sep + "site-packages" + os.sep
    if marker in normalized:
        return "site-packages/" + normalized.split(marker, 1)[1].replace(os.sep, "/")
    try:
        relative = os.path.relpath(normalized, _PROJECT_ROOT)
    except ValueError:                                # another drive (Windows)
        relative = os.path.basename(normalized)
    if relative.startswith(".."):
        relative = os.path.basename(normalized)
    return relative.replace(os.sep, "/")


def _database_message(error: BaseException) -> str | None:
    """SQLAlchemy DBAPI errors: driver message and SQL statement, never parameters."""
    for cls in type(error).__mro__:
        if _qualified(cls) == "sqlalchemy.exc.DBAPIError":
            original = getattr(error, "orig", None)
            statement = " ".join(str(getattr(error, "statement", "") or "").split())[:MAX_SQL_CHARS]
            driver = f"{type(original).__name__}: {original}" if original is not None else ""
            return f"{driver}; SQL: {statement}" if statement else driver
    return None


def _safe_message(error: BaseException) -> str | None:
    database = _database_message(error)
    if database is not None:
        return database
    if any(_qualified(cls) in SAFE_MESSAGE_TYPES for cls in type(error).__mro__):
        if hasattr(error, "code") and hasattr(error, "message"):    # AppException-like
            return f"{error.code}: {error.message}"
        return str(error)
    return None


def _locations(error: BaseException) -> str:
    frames = traceback.extract_tb(error.__traceback__)[-MAX_FRAMES:]
    return " <- ".join(f"{_short_path(f.filename)}:{f.lineno} in {f.name}" for f in reversed(frames))


def describe_exception(error: BaseException) -> str:
    """
    One line: each exception in the chain as `Type[: safe message] at
    file:line in function <- ...`, innermost frame first.
    """
    parts, seen, current = [], set(), error
    while current is not None and id(current) not in seen and len(parts) < MAX_CHAIN:
        seen.add(id(current))
        text = _qualified(type(current))
        message = _safe_message(current)
        if message:
            text += f": {message}"
        where = _locations(current)
        if where:
            text += f" at {where}"
        parts.append(text)
        current = current.__cause__ if current.__cause__ is not None else (
            None if current.__suppress_context__ else current.__context__)
    return " | caused by ".join(parts)
