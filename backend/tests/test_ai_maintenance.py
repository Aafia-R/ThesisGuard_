"""CP6b retention maintenance: lease ownership, scheduling, time limit and what is deleted."""

import asyncio
import threading
from dataclasses import replace
from datetime import date, timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from backend.modules.ai_governance import maintenance
from backend.modules.ai_governance.maintenance import claim, release, run_maintenance_if_due
from backend.shared.ai_catalog import load_catalog
from backend.tests.governance_support import (  # noqa: F401  (fixtures)
    NOW,
    add_user,
    fresh_db,
    give_consent,
    governance_template,
)

SETTINGS = SimpleNamespace(ai_maintenance_max_seconds=300, ai_call_stale_after_minutes=60,
                           ai_maintenance_check_seconds=3600)


@pytest.fixture
def db(fresh_db):
    add_user(fresh_db, 7)
    return fresh_db


def run(db, at=NOW, **kwargs):
    return run_maintenance_if_due(settings=kwargs.pop("settings", SETTINGS), catalog_loader=load_catalog,
                                  session_factory=db.Immediate, clock=lambda: at, **kwargs)


def lease(db):
    return db.rows("SELECT owner_token, lease_until, last_finished_at FROM maintenance_runs")[0]


def add_record(db, created_at: str, request_id: str, status="completed", consent_id=None):
    with db.raw() as connection:
        connection.execute(
            "INSERT INTO ai_call_records (request_id, attempt_no, attempt_kind, user_id, consent_id, "
            "consent_required, task, task_version, purpose, data_class, profile, destination, destination_plan, "
            "model_key, provider_model, terms_checked, terms_url, facts_fingerprint, status, usage_day, "
            "reserved_input_tokens, reserved_output_tokens, fields_sent, created_at) VALUES "
            f"(?, 1, 'initial', 7, ?, ?, 't', 1, 'viva_preparation', 'confidential', 'fyp_demo', 'groq_free', "
            f"'free', 'm', 'pm', '2026-11-22', 'u', ?, 'authorized', ?, 1, 9, '{{}}', ?)",
            (request_id, consent_id, 1 if consent_id else 0, "a" * 64, created_at[:10], created_at))
        if status == "completed":
            connection.execute(
                "UPDATE ai_call_records SET status = 'completed', transmitted = 'yes', outcome = 'ok', "
                "charged_requests = 1, charged_tokens = 10, completed_at = created_at WHERE request_id = ?",
                (request_id,))


def test_runs_at_most_once_per_24_hours(db):
    assert run(db) == "finished"
    assert run(db, NOW + timedelta(hours=23)) == "not_due"
    assert run(db, NOW + timedelta(hours=24)) == "finished"
    assert lease(db)[0] is None and lease(db)[1] is None


def test_retention_deletes_only_expired_data_and_keeps_referenced_consents(db):
    old = (NOW - timedelta(days=91)).strftime("%Y-%m-%d %H:%M:%S.%f")
    recent = (NOW - timedelta(days=10)).strftime("%Y-%m-%d %H:%M:%S.%f")
    referenced = give_consent(db, now=NOW - timedelta(days=200))     # ended long ago, still referenced
    unreferenced = give_consent(db, purpose="thesis_analysis", now=NOW - timedelta(days=200))
    active = give_consent(db, data_class="personal", now=NOW - timedelta(days=30))
    with db.raw() as connection:
        connection.execute("UPDATE ai_consents SET ended_at = ?, end_reason = 'revoked' WHERE id IN (?, ?)",
                           ((NOW - timedelta(days=150)).strftime("%Y-%m-%d %H:%M:%S.%f"),
                            referenced.id, unreferenced.id))
        connection.execute("INSERT INTO ai_usage_user_counters (user_id, day, requests) VALUES "
                           "(7, '2026-10-01', 1), (7, '2026-11-20', 1)")
        connection.execute("INSERT INTO ai_usage_shared_counters (scope, subject, day) VALUES "
                           "('global', '', '2026-10-01'), ('global', '', '2026-11-20')")
    add_record(db, old, "1" * 32)
    add_record(db, recent, "2" * 32, consent_id=referenced.id)

    assert run(db) == "finished"
    assert db.rows("SELECT request_id FROM ai_call_records") == [("2" * 32,)]
    assert db.rows("SELECT day FROM ai_usage_user_counters") == [("2026-11-20",)]
    assert db.rows("SELECT day FROM ai_usage_shared_counters") == [("2026-11-20",)]
    remaining = {row[0] for row in db.rows("SELECT id FROM ai_consents")}
    assert remaining == {referenced.id, active.id}       # referenced kept; active never purged


def test_stale_and_expired_consents_are_ended_and_abandoned_calls_completed(db, monkeypatch):
    expired = give_consent(db, now=NOW - timedelta(days=400))
    valid = give_consent(db, purpose="thesis_analysis")
    catalog = load_catalog()
    monkeypatch.setattr(maintenance, "BATCH", 1)              # forces several batches per step
    add_record(db, (NOW - timedelta(hours=3)).strftime("%Y-%m-%d %H:%M:%S.%f"), "3" * 32, status="authorized")
    assert run_maintenance_if_due(settings=SETTINGS, catalog_loader=lambda: catalog, session_factory=db.Immediate,
                                  clock=lambda: NOW) == "finished"
    assert db.rows("SELECT end_reason, ended_at = expires_at FROM ai_consents WHERE id = ?", expired.id) \
        == [("expired", 1)]
    assert db.rows("SELECT ended_at FROM ai_consents WHERE id = ?", valid.id) == [(None,)]
    assert db.rows("SELECT status, transmitted, outcome FROM ai_call_records") \
        == [("completed", "assumed", "abandoned")]

    groq = catalog.destinations["groq_free"]
    catalog.destinations["groq_free"] = replace(groq, terms_checked=date(2026, 11, 23))
    assert run_maintenance_if_due(settings=SETTINGS, catalog_loader=lambda: catalog, session_factory=db.Immediate,
                                  clock=lambda: NOW + timedelta(days=1)) == "finished"
    assert db.rows("SELECT end_reason, ended_at FROM ai_consents WHERE id = ?", valid.id) \
        == [("terms_changed", "2026-11-25 12:00:00.000000")]     # first detection


def test_recovery_never_uses_a_threshold_below_the_catalog_floor(db):
    """
    A process configured with a too-small AI_CALL_STALE_AFTER_MINUTES (e.g. one
    with AI disabled, where the setting is not validated) must still not treat
    another process's live call as abandoned: the slowest catalog model (900 s)
    needs 33 minutes.
    """
    tiny = SimpleNamespace(**{**vars(SETTINGS), "ai_call_stale_after_minutes": 1})
    add_record(db, (NOW - timedelta(minutes=30)).strftime("%Y-%m-%d %H:%M:%S.%f"), "5" * 32, status="authorized")
    assert run(db, settings=tiny) == "finished"
    assert db.rows("SELECT status FROM ai_call_records") == [("authorized",)]       # still running: kept
    assert run(db, NOW + timedelta(days=1, minutes=4), settings=tiny) == "finished"   # now 34 min + 1 day old
    assert db.rows("SELECT status, outcome FROM ai_call_records") == [("completed", "abandoned")]


def test_without_a_catalog_recovery_is_skipped_but_other_clean_up_runs(db):
    def broken_catalog():
        raise OSError("catalog unreadable")

    add_record(db, (NOW - timedelta(days=2)).strftime("%Y-%m-%d %H:%M:%S.%f"), "6" * 32, status="authorized")
    add_record(db, (NOW - timedelta(days=91)).strftime("%Y-%m-%d %H:%M:%S.%f"), "7" * 32)
    assert run_maintenance_if_due(settings=SETTINGS, catalog_loader=broken_catalog,
                                  session_factory=db.Immediate, clock=lambda: NOW) == "finished"
    assert db.rows("SELECT request_id, status FROM ai_call_records") == [("6" * 32, "authorized")]


def test_lease_expiry_allows_takeover_and_the_old_owner_cannot_finish(db):
    token_a = claim(db.Immediate, NOW)
    assert token_a and claim(db.Immediate, NOW + timedelta(minutes=4)) is None     # lease still valid
    token_b = claim(db.Immediate, NOW + timedelta(minutes=6))                       # A stalled: takeover
    assert token_b and token_b != token_a
    assert release(db.Immediate, token_a, NOW + timedelta(minutes=7), finished=True) is False
    assert lease(db)[0] == token_b and lease(db)[2] is None                         # nothing recorded for A
    assert release(db.Immediate, token_b, NOW + timedelta(minutes=8), finished=True) is True
    assert lease(db)[2] == "2026-11-24 12:08:00.000000"


def test_owner_that_loses_its_lease_stops_without_doing_the_batch(db):
    old = (NOW - timedelta(days=91)).strftime("%Y-%m-%d %H:%M:%S.%f")
    add_record(db, old, "4" * 32)
    taken = []

    def takeover(step):
        if step == "delete_call_records" and not taken:
            with db.raw() as connection:          # lease runs out while A is stalled...
                connection.execute("UPDATE maintenance_runs SET lease_until = '2000-01-01 00:00:00.000000'")
            taken.append(claim(db.Immediate, NOW))  # ...and B claims it

    assert run(db, between_batches=takeover) == "ownership_lost"
    assert db.rows("SELECT request_id FROM ai_call_records") == [("4" * 32,)]       # A's batch never ran
    assert lease(db)[0] == taken[0] and lease(db)[2] is None                        # B still owns it


def test_time_limit_pauses_without_recording_completion(db):
    ticks = iter([0, 0, 10_000] + [10_000] * 50)
    assert run(db, monotonic=lambda: next(ticks)) == "time_limit"
    assert lease(db) == (None, None, None)
    assert run(db) == "finished"                            # still due: continues on the next check


def test_concurrent_runs_never_overlap(db):
    start, results = threading.Barrier(4), []

    def worker():
        start.wait()
        results.append(run(db))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results.count("finished") == 1
    assert set(results) <= {"finished", "busy", "not_due"}


def test_background_loop_checks_periodically_and_stops_cleanly(monkeypatch):
    calls = []
    monkeypatch.setattr(maintenance, "run_maintenance_if_due", lambda **kwargs: calls.append(kwargs))

    async def scenario():
        task = asyncio.create_task(maintenance.maintenance_loop(
            settings=SimpleNamespace(ai_maintenance_check_seconds=0.01)))
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert len(calls) >= 2


def test_maintenance_waits_for_an_open_authorisation_transaction(db):
    """Maintenance uses its own transactions: it queues behind T1, never runs inside it."""
    session = db.Immediate()
    session.begin()
    session.execute(text("SELECT 1"))            # BEGIN IMMEDIATE: now holds the write lock
    results = []
    worker = threading.Thread(target=lambda: results.append(run(db)))
    worker.start()
    worker.join(0.3)
    assert worker.is_alive() and results == []
    session.commit()
    session.close()
    worker.join(10)
    assert results == ["finished"]
