from datetime import datetime, timezone

from sqlalchemy import DateTime
from sqlalchemy.types import TypeDecorator


class UTCDateTime(TypeDecorator):
    """
    A datetime column that always holds UTC and always returns
    timezone-aware values.

    SQLite has no timezone support: it stores datetimes as plain text and
    returns them without timezone information. This type:
      - on write: converts timezone-aware values to UTC; treats values
        without timezone information as already being UTC;
      - on read: attaches the UTC timezone.

    The stored text is identical to plain DateTime (for example
    "2026-11-22 09:17:59.980273"), so no migration is needed and existing
    rows keep comparing correctly. Pydantic then serialises these values
    with a "Z" suffix, e.g. "2026-11-22T09:17:59.980273Z".
    """

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect):
        if value is None:
            return None

        if value.tzinfo is None:
            return value

        return value.astimezone(timezone.utc).replace(tzinfo=None)

    def process_result_value(self, value: datetime | None, dialect):
        if value is None:
            return None

        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)

        return value.astimezone(timezone.utc)
