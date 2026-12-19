"""
CP6b database rules, exercised with RAW SQL on fresh temporary databases
(foreign keys on): every CHECK, every trigger, and account deletion. The database must reject
invalid rows even if application code were wrong.
"""

import re
import shutil
import sqlite3

import pytest
from sqlalchemy import CheckConstraint

from backend.database.base import Base
from backend.tests.governance_support import (  # noqa: F401  (fixtures)
    add_user,
    fresh_db,
    governance_template,
)

FP = "a" * 64
RID = "b" * 32

RECORD = {
    "request_id": RID, "attempt_no": 1, "attempt_kind": "initial", "user_id": 7, "consent_id": None,
    "consent_required": 0, "task": "t", "task_version": 1, "purpose": "viva_preparation",
    "data_class": "confidential", "profile": "fyp_demo", "destination": "groq_free",
    "destination_plan": "free", "model_key": "m", "provider_model": "pm", "terms_checked": "2026-11-22",
    "terms_url": "https://example.com/terms", "facts_fingerprint": FP, "status": "authorized",
    "usage_day": "2026-11-24", "reserved_input_tokens": 100, "reserved_output_tokens": 800,
    "fields_sent": '{"pages": 1}', "created_at": "2026-11-24 12:00:00.000000",
}
COMPLETION = {"status": "completed", "transmitted": "yes", "outcome": "ok", "charged_requests": 1,
              "charged_tokens": 150, "input_tokens": 100, "output_tokens": 50, "duration_ms": 5,
              "completed_at": "2026-11-24 12:00:01.000000"}
CONSENT = {
    "user_id": 7, "destination": "groq_free", "purpose": "viva_preparation", "data_class": "confidential",
    "terms_checked": "2026-11-22", "terms_url": "https://example.com/terms", "facts_fingerprint": FP,
    "consent_text_version": 1, "granted_at": "2026-11-24 12:00:00.000000",
    "expires_at": "2027-11-24 12:00:00.000000",
}


def insert(connection, table, row):
    columns = ", ".join(row)
    marks = ", ".join("?" for _ in row)
    return connection.execute(f"INSERT INTO {table} ({columns}) VALUES ({marks})", tuple(row.values())).lastrowid


@pytest.fixture
def conn(fresh_db):
    add_user(fresh_db, 7)
    add_user(fresh_db, 8)
    connection = fresh_db.raw()
    yield connection
    connection.close()


def rejects(connection, sql, params=()):
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(sql, params)


# --- Counters ---------------------------------------------------------------------------------


@pytest.mark.parametrize("table, keys", [
    ("ai_usage_user_counters", {"user_id": 7, "day": "2026-11-24"}),
    ("ai_usage_shared_counters", {"scope": "global", "subject": "", "day": "2026-11-24"}),
])
def test_counter_constraints(conn, table, keys):
    insert(conn, table, keys)
    assert conn.execute(f"SELECT requests, tokens FROM {table}").fetchone() == (0, 0)   # DEFAULT 0
    for column in keys:
        rejects(conn, f"UPDATE {table} SET {column} = NULL")
    for column in ("requests", "tokens"):
        rejects(conn, f"UPDATE {table} SET {column} = NULL")
        rejects(conn, f"UPDATE {table} SET {column} = {column} - 999")
        rejects(conn, f"UPDATE {table} SET {column} = 'abc'")           # text would pass ">= 0"
        rejects(conn, f"UPDATE {table} SET {column} = 1.5")
    for bad_day in ("2026-02-30", "2026-13-01", "26-11-24", "2026-11-24 00:00"):
        rejects(conn, f"UPDATE {table} SET day = ?", (bad_day,))
    rejects(conn, f"INSERT INTO {table} ({', '.join(keys)}) VALUES ({', '.join('?' * len(keys))})",
            tuple(keys.values()))                                          # duplicate primary key
    conn.execute(f"UPDATE {table} SET requests = '5'")                    # well-formed numeric text
    assert conn.execute(f"SELECT typeof(requests) FROM {table}").fetchone() == ("integer",)


def test_shared_counter_scope_and_user_counter_foreign_key(conn):
    rejects(conn, "INSERT INTO ai_usage_shared_counters (scope, subject, day) VALUES ('model', '', '2026-11-24')")
    rejects(conn, "INSERT INTO ai_usage_shared_counters (scope, subject, day) VALUES ('global', 'x', '2026-11-24')")
    rejects(conn, "INSERT INTO ai_usage_user_counters (user_id, day) VALUES (999, '2026-11-24')")
    rejects(conn, "INSERT INTO ai_usage_user_counters (user_id, day) VALUES ('seven', '2026-11-24')")


# --- Call records -------------------------------------------------------------------------------


def test_a_valid_record_is_accepted_and_ids_are_autoincrement(conn):
    insert(conn, "ai_call_records", RECORD)
    sql = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'ai_call_records'").fetchone()[0]
    assert "AUTOINCREMENT" in sql


@pytest.mark.parametrize("change", [
    {"request_id": "B" * 32}, {"request_id": "b" * 31}, {"facts_fingerprint": "A" * 64},
    {"attempt_no": 0}, {"attempt_no": "abc"}, {"attempt_kind": "retry"},           # retry with attempt 1
    {"attempt_kind": "other"}, {"consent_required": 2}, {"consent_required": "yes"},
    {"task_version": 0}, {"purpose": "marketing"}, {"data_class": "secret"},
    {"purpose": "diagnostics"},                                                     # with confidential data
    {"terms_checked": "2026-02-30"}, {"terms_url": None}, {"usage_day": "2026-11-25"},  # != created_at day
    {"fields_sent": "not json"}, {"fields_sent": "[1, 2]"},
    {"reserved_input_tokens": -1}, {"reserved_input_tokens": "abc"},
    {"reserved_output_tokens": 0}, {"reserved_output_tokens": "abc"},
    {"status": "completed"}, {"status": "pending"},
    {"transmitted": "yes"},                                                         # completion field on insert
    {"user_id": "abc"}, {"user_id": 999},                                           # type, foreign key
    {"request_id": None}, {"task": None}, {"created_at": None},
])
def test_invalid_records_are_rejected(conn, change):
    rejects(conn, *_insert_sql({**RECORD, **change}))


def _insert_sql(row):
    return (f"INSERT INTO ai_call_records ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
            tuple(row.values()))


def test_diagnostics_records_must_be_synthetic(conn):
    insert(conn, "ai_call_records", {**RECORD, "purpose": "diagnostics", "data_class": "synthetic"})


def test_consent_required_records_need_their_consent(conn):
    rejects(conn, *_insert_sql({**RECORD, "consent_required": 1, "consent_id": None}))
    consent_id = insert(conn, "ai_consents", CONSENT)
    insert(conn, "ai_call_records", {**RECORD, "consent_required": 1, "consent_id": consent_id})


@pytest.mark.parametrize("change", [
    {"charged_requests": None}, {"completed_at": None}, {"outcome": None},
    {"charged_requests": 2}, {"charged_requests": "one"},
    {"charged_tokens": -5}, {"charged_tokens": "abc"},
    {"charged_requests": 0, "charged_tokens": 5},                        # no request, but tokens
    {"transmitted": "no", "charged_requests": 1},                        # never sent, but charged
    {"transmitted": "assumed", "charged_tokens": 100},                   # ambiguous must charge in full
    {"outcome": "abandoned"},                                            # abandoned must be "assumed"
    {"outcome": "Has Spaces"}, {"completed_at": "2026-11-24 11:00:00.000000"},
    {"input_tokens": -1}, {"output_tokens": "abc"}, {"duration_ms": -3},
])
def test_invalid_completions_are_rejected(conn, change):
    record_id = insert(conn, "ai_call_records", RECORD)
    values = {**COMPLETION, **change}
    assignments = ", ".join(f"{column} = ?" for column in values)
    rejects(conn, f"UPDATE ai_call_records SET {assignments} WHERE id = ?", (*values.values(), record_id))


def test_authorized_records_cannot_be_half_completed(conn):
    record_id = insert(conn, "ai_call_records", RECORD)
    rejects(conn, "UPDATE ai_call_records SET outcome = 'ok' WHERE id = ?", (record_id,))


def _complete(conn, record_id, **extra):
    values = {**COMPLETION, **extra}
    assignments = ", ".join(f"{column} = ?" for column in values)
    conn.execute(f"UPDATE ai_call_records SET {assignments} WHERE id = ?", (*values.values(), record_id))


def test_the_database_does_not_know_who_completes_a_record(conn):
    """A VALID direct completion succeeds: the database checks shape, not the caller."""
    record_id = insert(conn, "ai_call_records", RECORD)
    _complete(conn, record_id)
    assert conn.execute("SELECT status FROM ai_call_records").fetchone() == ("completed",)


def test_completed_records_are_frozen(conn):
    consent_id = insert(conn, "ai_consents", CONSENT)
    record_id = insert(conn, "ai_call_records", {**RECORD, "consent_required": 1, "consent_id": consent_id})
    _complete(conn, record_id)
    for assignment in ("outcome = 'changed'", "charged_tokens = 1", "status = 'authorized'",
                       "user_id = NULL, outcome = 'x'", "consent_id = NULL, charged_tokens = 0",
                       "user_id = 8", "transmitted = 'no'", "completed_at = '2026-11-25 00:00:00.000000'"):
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            conn.execute(f"UPDATE ai_call_records SET {assignment} WHERE id = ?", (record_id,))
    # Exactly the account-deletion transition is allowed: foreign keys to NULL, alone or together.
    conn.execute("UPDATE ai_call_records SET consent_id = NULL WHERE id = ?", (record_id,))
    conn.execute("UPDATE ai_call_records SET user_id = NULL WHERE id = ?", (record_id,))
    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        conn.execute("UPDATE ai_call_records SET user_id = NULL WHERE id = ?", (record_id,))   # no-op change


@pytest.mark.parametrize("column, value", [
    ("request_id", "c" * 32), ("destination", "other"), ("model_key", "other"), ("terms_checked", "2026-11-01"),
    ("terms_url", "https://changed.example"), ("facts_fingerprint", "c" * 64), ("purpose", "thesis_analysis"),
    ("data_class", "personal"), ("reserved_input_tokens", 1),
    ("created_at", "2026-11-24 12:00:00.000001"), ("fields_sent", '{"pages": 2}'), ("user_id", 8),
])
def test_provenance_never_changes_even_while_authorized(conn, column, value):
    record_id = insert(conn, "ai_call_records", RECORD)
    with pytest.raises(sqlite3.IntegrityError, match="provenance"):
        conn.execute(f"UPDATE ai_call_records SET {column} = ? WHERE id = ?", (value, record_id))


# --- Consents ------------------------------------------------------------------------------------


@pytest.mark.parametrize("change", [
    {"purpose": "diagnostics"}, {"purpose": "marketing"}, {"data_class": "synthetic"},
    {"facts_fingerprint": "A" * 64}, {"facts_fingerprint": "g" * 64}, {"facts_fingerprint": "a" * 63},
    {"terms_checked": "2026-02-29"}, {"consent_text_version": 0}, {"consent_text_version": "1a"},
    {"expires_at": "2026-11-24 12:00:00.000000"}, {"end_reason": "revoked"},
    {"ended_at": "2026-11-25 00:00:00.000000"}, {"end_reason": "superseded", "ended_at": "2026-11-25 00:00:00.000000"},
    {"end_reason": "expired", "ended_at": "2026-12-01 00:00:00.000000"},
    {"user_id": None}, {"user_id": 999},
])
def test_invalid_consents_are_rejected(conn, change):
    row = {**CONSENT, **change}
    rejects(conn, f"INSERT INTO ai_consents ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
            tuple(row.values()))


def test_one_active_consent_per_scope_and_ending_happens_once(conn):
    first = insert(conn, "ai_consents", CONSENT)
    rejects(conn, f"INSERT INTO ai_consents ({', '.join(CONSENT)}) VALUES ({', '.join('?' * len(CONSENT))})",
            tuple(CONSENT.values()))
    for assignment in ("destination = 'other'", "terms_checked = '2026-11-01'", "granted_at = '2026-11-01 00:00:00.000000'",
                       "expires_at = '2028-01-01 00:00:00.000000'", "consent_text_version = 2"):
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            conn.execute(f"UPDATE ai_consents SET {assignment} WHERE id = ?", (first,))
    conn.execute("UPDATE ai_consents SET ended_at = '2026-11-25 00:00:00.000000', end_reason = 'revoked' WHERE id = ?",
                 (first,))
    for assignment in ("ended_at = NULL, end_reason = NULL", "end_reason = 'terms_changed'",
                       "ended_at = '2026-11-26 00:00:00.000000'"):
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(f"UPDATE ai_consents SET {assignment} WHERE id = ?", (first,))
    insert(conn, "ai_consents", CONSENT)       # a new active consent after the old one ended


# --- Account deletion (real foreign-key actions) ---------------------------------------------------------


def test_deleting_a_user_nulls_their_records_and_removes_consents_and_counters(conn):
    consent_id = insert(conn, "ai_consents", CONSENT)
    record_id = insert(conn, "ai_call_records", {**RECORD, "consent_required": 1, "consent_id": consent_id})
    _complete(conn, record_id)
    insert(conn, "ai_call_records", {**RECORD, "request_id": "d" * 32, "user_id": 8})
    insert(conn, "ai_usage_user_counters", {"user_id": 7, "day": "2026-11-24", "requests": 1, "tokens": 150})
    insert(conn, "ai_usage_shared_counters", {"scope": "global", "subject": "", "day": "2026-11-24",
                                              "requests": 2, "tokens": 300})
    before = conn.execute("SELECT * FROM ai_call_records WHERE id = ?", (record_id,)).fetchone()
    columns = [c[1] for c in conn.execute("PRAGMA table_info(ai_call_records)")]

    conn.execute("DELETE FROM users WHERE id = 7")

    after = dict(zip(columns, conn.execute("SELECT * FROM ai_call_records WHERE id = ?", (record_id,)).fetchone()))
    expected = dict(zip(columns, before))
    assert after["user_id"] is None and after["consent_id"] is None
    assert {k: v for k, v in after.items() if k not in ("user_id", "consent_id")} == \
           {k: v for k, v in expected.items() if k not in ("user_id", "consent_id")}
    assert conn.execute("SELECT COUNT(*) FROM ai_consents").fetchone() == (0,)
    assert conn.execute("SELECT COUNT(*) FROM ai_usage_user_counters").fetchone() == (0,)
    assert conn.execute("SELECT requests, tokens FROM ai_usage_shared_counters").fetchone() == (2, 300)
    assert conn.execute("SELECT user_id FROM ai_call_records WHERE request_id = ?", ("d" * 32,)).fetchone() == (8,)
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_deleting_one_consent_only_nulls_consent_id(conn):
    consent_id = insert(conn, "ai_consents", CONSENT)
    record_id = insert(conn, "ai_call_records", {**RECORD, "consent_required": 1, "consent_id": consent_id})
    _complete(conn, record_id)
    conn.execute("DELETE FROM ai_consents WHERE id = ?", (consent_id,))
    assert conn.execute("SELECT user_id, consent_id, status FROM ai_call_records").fetchone() == (7, None, "completed")


# --- Availability column ----------------------------------------------------------------------------------


def test_availability_check(conn):
    conn.execute("INSERT INTO thesis_documents (id, user_id, original_filename, stored_filename, file_path, "
                 "file_size, status, processing_status, uploaded_at) VALUES "
                 "(1, 7, 'a.pdf', 'a.pdf', 'x', 1, 'uploaded', 'pending', '2026-01-01 00:00:00')")
    assert conn.execute("SELECT availability_declaration, availability_updated_at FROM thesis_documents") \
        .fetchone() == ("none", None)
    rejects(conn, "UPDATE thesis_documents SET availability_declaration = 'declared_published'")
    rejects(conn, "UPDATE thesis_documents SET availability_declaration = 'public', "
                  "availability_updated_at = '2026-11-24 00:00:00'")
    rejects(conn, "UPDATE thesis_documents SET availability_declaration = NULL")
    conn.execute("UPDATE thesis_documents SET availability_declaration = 'declared_published', "
                 "availability_updated_at = '2026-11-24 00:00:00'")


# --- Database schema matches the models ----------------------------------------------------------------------------


def test_database_has_the_model_check_constraints_triggers_and_seed_row(fresh_db):
    tables = ("ai_consents", "ai_call_records", "ai_usage_user_counters", "ai_usage_shared_counters",
              "maintenance_runs", "thesis_documents")
    for table in tables:
        sql = fresh_db.scalar("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", table)
        in_database = set(re.findall(r"CONSTRAINT (ck_\w+) CHECK", sql))
        in_model = {c.name for c in Base.metadata.tables[table].constraints
                    if isinstance(c, CheckConstraint) and c.name}
        assert in_database == in_model, table
    triggers = {row[0] for row in fresh_db.rows("SELECT name FROM sqlite_master WHERE type = 'trigger'")}
    assert triggers == {"trg_ai_consents_immutable", "trg_ai_call_records_insert",
                        "trg_ai_call_records_provenance", "trg_ai_call_records_completed"}
    assert fresh_db.rows("SELECT name, owner_token FROM maintenance_runs") == [("ai_retention", None)]


def test_template_copy_is_isolated(fresh_db, governance_template, tmp_path):
    assert fresh_db.path.parent == tmp_path and fresh_db.path != governance_template
    shutil.copyfile(fresh_db.path, tmp_path / "copy.db")
