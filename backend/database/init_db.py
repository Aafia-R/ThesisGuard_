"""
Create the database schema on startup.

ThesisGuard has no migration tool: the tables come straight from the
SQLAlchemy models (`create_all`, which only creates what is missing), plus
the few things models cannot express on SQLite:

  * triggers that keep AI consents and call records honest
    (see backend/modules/ai_governance/models.py), and
  * the single `maintenance_runs` row used by the AI clean-up loop.

Everything here is idempotent, so it is safe to run on every start.
If you change a model on an existing database, delete thesisguard.db
(or alter the table yourself): create_all never changes existing tables.
"""

from sqlalchemy.engine import Engine

from backend.database.base import Base
from backend.database.connection import engine as default_engine

# --- ai_call_records column groups (used by the triggers) ------------------------

PROVENANCE_COLUMNS = (
    "id", "request_id", "attempt_no", "attempt_kind", "consent_required", "task",
    "task_version", "purpose", "data_class", "profile", "destination", "destination_plan",
    "model_key", "provider_model", "terms_checked", "terms_url", "facts_fingerprint",
    "usage_day", "reserved_input_tokens", "reserved_output_tokens", "fields_sent", "created_at",
)
COMPLETION_COLUMNS = (
    "status", "transmitted", "outcome", "charged_requests", "charged_tokens",
    "input_tokens", "output_tokens", "duration_ms", "completed_at",
)


def _unchanged(columns):
    return " AND ".join(f"NEW.{c} IS OLD.{c}" for c in columns)


def _only_nulled(column):
    """Unchanged, or changed from a value to NULL (ON DELETE SET NULL)."""
    return f"(NEW.{column} IS OLD.{column} OR (OLD.{column} IS NOT NULL AND NEW.{column} IS NULL))"


TRIGGERS = {
    "trg_ai_consents_immutable": f"""
CREATE TRIGGER IF NOT EXISTS trg_ai_consents_immutable BEFORE UPDATE ON ai_consents
WHEN NOT ({_unchanged(("id", "user_id", "destination", "purpose", "data_class", "terms_checked",
                        "terms_url", "facts_fingerprint", "consent_text_version", "granted_at",
                        "expires_at"))})
  OR (OLD.ended_at IS NOT NULL AND NOT ({_unchanged(("ended_at", "end_reason"))}))
BEGIN SELECT RAISE(ABORT, 'consent scope and provenance are immutable; a consent ends only once'); END
""",
    "trg_ai_call_records_insert": """
CREATE TRIGGER IF NOT EXISTS trg_ai_call_records_insert BEFORE INSERT ON ai_call_records
WHEN NEW.status IS NOT 'authorized'
  OR (NEW.consent_required = 1 AND NEW.consent_id IS NULL)
BEGIN SELECT RAISE(ABORT, 'call records start as authorized, with their consent when consent is required'); END
""",
    "trg_ai_call_records_provenance": f"""
CREATE TRIGGER IF NOT EXISTS trg_ai_call_records_provenance BEFORE UPDATE ON ai_call_records
WHEN NOT ({_unchanged(PROVENANCE_COLUMNS)}
          AND {_only_nulled("user_id")} AND {_only_nulled("consent_id")})
BEGIN SELECT RAISE(ABORT, 'call record provenance is immutable'); END
""",
    "trg_ai_call_records_completed": f"""
CREATE TRIGGER IF NOT EXISTS trg_ai_call_records_completed BEFORE UPDATE ON ai_call_records
WHEN OLD.status = 'completed' AND NOT (
      {_only_nulled("user_id")} AND {_only_nulled("consent_id")}
  AND (NEW.user_id IS NOT OLD.user_id OR NEW.consent_id IS NOT OLD.consent_id)
  AND {_unchanged(PROVENANCE_COLUMNS + COMPLETION_COLUMNS)})
BEGIN SELECT RAISE(ABORT, 'completed call records are immutable'); END
""",
}


def _import_models() -> None:
    """Register every SQLAlchemy model on Base.metadata."""
    import backend.models  # noqa: F401
    import backend.modules.documents  # noqa: F401
    import backend.modules.ai_governance  # noqa: F401
    import backend.modules.retrieval.models  # noqa: F401
    import backend.modules.thesis_analysis.models  # noqa: F401
    import backend.modules.literature.models  # noqa: F401
    import backend.modules.viva_questions.models  # noqa: F401
    import backend.modules.viva.models  # noqa: F401


def init_db(bind: Engine | None = None) -> None:
    """Create missing tables, triggers and seed rows. Safe to run repeatedly."""
    bind = bind or default_engine
    _import_models()
    Base.metadata.create_all(bind=bind)
    with bind.begin() as connection:
        for sql in TRIGGERS.values():
            connection.exec_driver_sql(sql)
        connection.exec_driver_sql(
            "INSERT OR IGNORE INTO maintenance_runs (name) VALUES ('ai_retention')"
        )


if __name__ == "__main__":
    init_db()
    print("Database ready.")
