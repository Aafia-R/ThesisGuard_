"""
CP6b: the authorisation transaction (T1), call records, charging, daily
limits and their concurrency. Every test uses its own fresh migrated SQLite
file and a mocked provider; nothing leaves the machine.
"""

import threading
from datetime import timedelta
from pathlib import Path

import httpx
import pytest

from backend.ai import errors
from backend.ai.service import Actor
from backend.ai.types import AIMessage, RateLimitInfo
from backend.ai.usage_gate import AttemptContext, compute_charge, reservation_estimate
from backend.modules.ai_governance.consents import revoke_consent
from backend.modules.ai_governance.usage import (
    DailyLimits,
    complete_call_record,
    model_window_usage,
    recover_abandoned_calls,
)
from backend.shared.ai_catalog import load_catalog
from backend.shared.data_classification import DataClass
from backend.tests.ai_support import confidential_page, draft_input
from backend.tests.governance_support import (  # noqa: F401  (fixtures)
    DEFAULT_LIMITS,
    GROQ_MODEL,
    NOW,
    SENTINEL,
    add_user,
    fresh_db,
    give_consent,
    governance_template,
    governed_service,
    ok_response,
)

BACKEND = Path(__file__).resolve().parents[1]


def run(service, user_id=7, **kwargs):
    return service.run_task("test_question_draft", draft_input(**kwargs), actor=Actor(user_id))


def records(db):
    return db.rows("SELECT attempt_no, attempt_kind, status, transmitted, outcome, charged_requests, "
                   "charged_tokens, consent_id, consent_required FROM ai_call_records ORDER BY id")


def user_counter(db, user_id=7):
    rows = db.rows("SELECT requests, tokens FROM ai_usage_user_counters WHERE user_id = ?", user_id)
    return rows[0] if rows else (0, 0)


def global_counter(db):
    rows = db.rows("SELECT requests, tokens FROM ai_usage_shared_counters")
    return rows[0] if rows else (0, 0)


@pytest.fixture
def consented(fresh_db):
    add_user(fresh_db, 7)
    consent = give_consent(fresh_db)
    return fresh_db, consent


# --- The normal path ------------------------------------------------------------------------


def test_successful_call_is_recorded_once_with_its_exact_consent_and_terms(consented):
    db, consent = consented
    service, seen, _ = governed_service(db, [ok_response()])
    run(service)

    assert len(seen) == 1
    assert records(db) == [(1, "initial", "completed", "yes", "ok", 1, 160, consent.id, 1)]
    row = db.rows("SELECT destination, destination_plan, model_key, terms_checked, terms_url, "
                  "facts_fingerprint, usage_day, purpose, data_class FROM ai_call_records")[0]
    catalog = load_catalog()
    groq = catalog.destinations["groq_free"]
    assert row[:5] == ("groq_free", groq.plan, GROQ_MODEL, groq.terms_checked.isoformat(), groq.terms_url)
    assert row[5] == consent.facts_fingerprint
    assert row[6:] == ("2026-11-24", "viva_preparation", "confidential")
    # Usage reported by the provider (120 + 40) replaces the reservation.
    assert user_counter(db) == (1, 160) and global_counter(db) == (1, 160)


def test_consent_is_required_and_nothing_is_sent_or_recorded_without_it(fresh_db):
    add_user(fresh_db, 7)
    service, seen, _ = governed_service(fresh_db, [ok_response()])
    with pytest.raises(errors.DataPolicyConsentRequiredError):
        run(service)
    assert seen == [] and records(fresh_db) == []
    assert user_counter(fresh_db) == (0, 0) and global_counter(fresh_db) == (0, 0)


def test_no_content_is_stored_in_call_records(consented):
    db, _ = consented
    service, _, _ = governed_service(db, [ok_response()])
    run(service, pages=[confidential_page(24, f"{SENTINEL} We surveyed 40 undergraduate students at "
                                              "one university to measure viva confidence.")],
        focus=f"Methodology {SENTINEL}")
    dump = "\n".join(db.raw().iterdump())
    assert SENTINEL not in dump
    fields = db.scalar("SELECT fields_sent FROM ai_call_records")
    assert "pages" in fields and "page_chars" in fields          # names and sizes only


def test_diagnostics_purpose_never_carries_student_data(consented):
    db, _ = consented
    from backend.tests.ai_support import make_task
    service, seen, _ = governed_service(db, [ok_response()], task=make_task(purpose="diagnostics"))
    with pytest.raises(errors.DataPolicyDeniedError) as caught:
        run(service)
    assert caught.value.detail == "diagnostics_synthetic_only"
    assert seen == [] and records(db) == []


# --- The consent race: final check immediately before sending --------------------------------


def test_revocation_while_waiting_in_the_limiter_blocks_the_send(consented):
    db, consent = consented

    def sleep(seconds):   # the request is queued in the per-minute limiter...
        revoke_consent(user_id=7, consent_id=consent.id, now=NOW, session_factory=db.Immediate)

    service, seen, _ = governed_service(db, [ok_response()], sleep=sleep)
    service.rate_limiter.observe(GROQ_MODEL, RateLimitInfo(remaining_tokens_minute=0, reset_tokens_seconds=5))
    with pytest.raises(errors.DataPolicyConsentRequiredError):
        run(service)
    # ...and the final check in T1 refuses: nothing sent, nothing reserved.
    assert seen == [] and records(db) == []
    assert user_counter(db) == (0, 0) and global_counter(db) == (0, 0)


def test_revocation_between_attempts_blocks_the_retry(consented):
    db, consent = consented
    revoked = []

    def sleep(seconds):
        revoke_consent(user_id=7, consent_id=consent.id, now=NOW, session_factory=db.Immediate)
        revoked.append(seconds)

    rejected = ok_response(status=429, headers={"retry-after": "1"})
    service, seen, _ = governed_service(db, [rejected, ok_response()], sleep=sleep)
    with pytest.raises(errors.DataPolicyConsentRequiredError):
        run(service)
    assert len(seen) == 1 and revoked
    # The documented rejection was refunded; the retry was never authorised.
    (row,) = records(db)
    assert row[:4] == (1, "initial", "completed", "yes") and row[5:] == (0, 0, consent.id, 1)
    assert user_counter(db) == (0, 0)


def test_a_repair_is_authorised_in_its_own_t1_with_its_own_record(consented):
    """Control for the next test: without revocation, the repair is a separate, authorised attempt."""
    db, consent = consented
    service, seen, _ = governed_service(db, [ok_response("not json"), ok_response()])
    result = run(service)
    assert result.provenance.repairs == 1 and len(seen) == 2
    assert records(db) == [
        (1, "initial", "completed", "yes", "ok", 1, 160, consent.id, 1),
        (2, "repair", "completed", "yes", "ok", 1, 160, consent.id, 1),
    ]
    assert user_counter(db) == (2, 320)


def test_revocation_after_the_initial_attempt_blocks_the_repair(consented, caplog):
    """
    Audit M3: the initial reply is invalid, so a repair is needed. The
    student revokes consent after the initial attempt was recorded and before
    the repair. The repair's own T1 must refuse it: no second request, no
    repair record, and the initial attempt's charge stays exactly as recorded.
    """
    db, consent = consented
    service, seen, gate = governed_service(db, [ok_response("not json"), ok_response()])
    authorisations = []
    original_authorize, original_complete = gate.authorize_attempt, gate.complete_attempt

    def counting_authorize(context):
        authorisations.append(context.attempt_kind)
        return original_authorize(context)

    def complete_then_revoke(reservation, context, **outcome):
        completed = original_complete(reservation, context, **outcome)
        if context.attempt_kind == "initial":           # after the initial attempt is recorded
            revoke_consent(user_id=7, consent_id=consent.id, now=NOW, session_factory=db.Immediate)
        return completed

    gate.authorize_attempt, gate.complete_attempt = counting_authorize, complete_then_revoke
    with caplog.at_level("INFO", logger="backend.ai.transmission"):
        with pytest.raises(errors.DataPolicyConsentRequiredError):
            run(service)

    assert authorisations == ["initial", "repair"]          # the repair asked T1 again...
    assert len(seen) == 1                                   # ...was refused, and never sent
    assert records(db) == [(1, "initial", "completed", "yes", "ok", 1, 160, consent.id, 1)]
    assert user_counter(db) == (1, 160) and global_counter(db) == (1, 160)   # no repair reservation left
    assert '"stage": "final"' in caplog.text and caplog.text.count('"event": "ai_attempt"') == 1


def test_changed_privacy_facts_block_the_next_attempt(consented):
    db, _ = consented
    catalog = load_catalog()
    from dataclasses import replace

    def sleep(seconds):
        groq = catalog.destinations["groq_free"]
        catalog.destinations["groq_free"] = replace(groq, retention="unknown")   # facts changed

    service, seen, _ = governed_service(db, [ok_response(status=429, headers={"retry-after": "1"}),
                                             ok_response()], catalog=catalog, sleep=sleep)
    with pytest.raises(errors.DataPolicyConsentRequiredError):
        run(service)
    assert len(seen) == 1 and len(records(db)) == 1


# --- Charging ------------------------------------------------------------------------------------


def test_reservation_formula():
    messages = [AIMessage("system", "x" * 30), AIMessage("user", "y" * 31)]
    assert reservation_estimate(messages, 800) == (21 + 16, 800)       # ceil(61/3) + 8 per message


@pytest.mark.parametrize("transmitted, rejection, input_tokens, output_tokens, expected", [
    ("no", False, None, None, (0, 0)),
    ("yes", True, None, None, (0, 0)),             # documented rejection: refunded
    ("assumed", False, None, None, (1, 1100)),     # ambiguous: full reservation
    ("yes", False, None, None, (1, 1100)),         # no usage reported: reservation
    ("yes", False, 50, None, (1, 850)),            # partial usage: reserved output fills the gap
    ("yes", False, 50, 20, (1, 70)),               # actual usage
    ("yes", False, 2000, 900, (1, 2900)),          # actual above the reservation is charged
])
def test_charge_rules(transmitted, rejection, input_tokens, output_tokens, expected):
    assert compute_charge(transmitted=transmitted, documented_rejection=rejection, reserved_input=300,
                          reserved_output=800, input_tokens=input_tokens, output_tokens=output_tokens) == expected


def test_connection_failure_is_refunded_and_the_retry_charged(consented):
    db, _ = consented
    service, seen, _ = governed_service(db, [httpx.ConnectError("refused"), ok_response()])
    run(service)
    rows = records(db)
    assert [r[:7] for r in rows] == [
        (1, "initial", "completed", "no", "ai_provider_unreachable", 0, 0),
        (2, "retry", "completed", "yes", "ok", 1, 160),
    ]
    assert user_counter(db) == (1, 160)


def test_ambiguous_timeout_keeps_the_full_reservation(consented):
    db, _ = consented
    service, _, _ = governed_service(db, [httpx.ReadTimeout("slow")])
    with pytest.raises(errors.ProviderTimeoutError):
        run(service)
    (row,) = db.rows("SELECT transmitted, charged_requests, charged_tokens, "
                     "reserved_input_tokens + reserved_output_tokens FROM ai_call_records")
    assert row[0] == "assumed" and row[1] == 1 and row[2] == row[3]
    assert user_counter(db) == (1, row[3])


def test_usage_above_the_reservation_pushes_a_counter_over_its_limit_and_blocks_the_next(consented):
    db, _ = consented
    limits = DailyLimits(user_requests=10, user_tokens=3000, global_requests=100, global_tokens=10**6)
    big = ok_response()
    big_body = big.json()
    big_body["usage"] = {"prompt_tokens": 2500, "completion_tokens": 900}
    service, seen, _ = governed_service(db, [httpx.Response(200, json=big_body), ok_response()], limits=limits)
    # 2500 reported prompt tokens for a small prompt exceed ThesisGuard's
    # conservative estimate, so the answer is not used (CP9 context guard)...
    with pytest.raises(errors.AIContextOverflowSuspectedError):
        run(service)
    assert user_counter(db) == (1, 3400)                 # ...but usage is recorded honestly, above the 3000 limit
    with pytest.raises(errors.AIUsageLimitError) as caught:
        run(service)
    assert caught.value.scope == "user" and len(seen) == 1


# --- Limits ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("limits, scope", [
    (DailyLimits(1, 10**6, 100, 10**7), "user"),
    (DailyLimits(100, 10**6, 1, 10**7), "global"),
])
def test_daily_limits_block_before_sending(consented, limits, scope):
    db, _ = consented
    service, seen, _ = governed_service(db, [ok_response(), ok_response()], limits=limits)
    run(service)
    with pytest.raises(errors.AIUsageLimitError) as caught:
        run(service)
    assert caught.value.scope == scope and caught.value.transmitted == "no"
    assert len(seen) == 1 and len(records(db)) == 1


def test_model_daily_quota_uses_a_conservative_window_and_counts_in_flight_calls(consented):
    db, _ = consented
    catalog = load_catalog()
    from dataclasses import replace
    model = catalog.models[GROQ_MODEL]
    catalog.models[GROQ_MODEL] = replace(model, rate_limits=replace(model.rate_limits, rpd=2))
    clock = [NOW]
    service, seen, gate = governed_service(db, [ok_response()] * 3, catalog=catalog, clock=lambda: clock[0])
    run(service)
    # An in-flight (authorised, not completed) call counts at its full reservation.
    context = _context(catalog, attempt_no=1, request_id="b" * 32)
    gate.authorize_attempt(context)
    with pytest.raises(errors.AIUsageLimitError) as caught:
        run(service)
    assert caught.value.scope == "model"
    clock[0] = NOW + timedelta(hours=24, minutes=30)      # unknown window: 25 hours, not 24
    with pytest.raises(errors.AIUsageLimitError):
        run(service)
    clock[0] = NOW + timedelta(hours=25, minutes=1)
    run(service)
    assert len(seen) == 2


def test_utc_midnight_quota_uses_exact_utc_days(consented):
    db, _ = consented
    catalog = load_catalog()
    from dataclasses import replace
    model = catalog.models[GROQ_MODEL]
    catalog.models[GROQ_MODEL] = replace(model, rate_limits=replace(model.rate_limits, rpd=1,
                                                                    daily_reset="utc_midnight"))
    clock = [NOW]
    service, _, _ = governed_service(db, [ok_response()] * 2, catalog=catalog, clock=lambda: clock[0])
    run(service)
    clock[0] = NOW.replace(hour=23, minute=59)
    with pytest.raises(errors.AIUsageLimitError):
        run(service)
    clock[0] = NOW.replace(hour=0) + timedelta(days=1)    # 00:00 UTC next day: fresh bucket
    run(service)
    assert model_window_usage(db.Session(), catalog.models[GROQ_MODEL], clock[0]) == (1, 160)


def test_limits_survive_a_restart_and_reset_on_the_next_utc_day(consented):
    db, _ = consented
    limits = DailyLimits(1, 10**6, 100, 10**7)
    service, _, _ = governed_service(db, [ok_response()], limits=limits)
    run(service)
    restarted, seen, _ = governed_service(db, [ok_response()], limits=limits)     # a new process
    with pytest.raises(errors.AIUsageLimitError):
        run(restarted)
    tomorrow, seen, _ = governed_service(db, [ok_response()], limits=limits,
                                         clock=lambda: NOW + timedelta(days=1))
    run(tomorrow)
    assert db.rows("SELECT day, requests FROM ai_usage_user_counters ORDER BY day") == [
        ("2026-11-24", 1), ("2026-11-25", 1)]


def _context(catalog, attempt_no=1, request_id="a" * 32, user_id=7, kind=None):
    model = catalog.models[GROQ_MODEL]
    return AttemptContext(
        request_id=request_id, attempt_no=attempt_no, attempt_kind=kind or ("initial" if attempt_no == 1 else "retry"),
        user_id=user_id, task="test_question_draft", task_version=1, purpose="viva_preparation",
        data_class=DataClass.CONFIDENTIAL, model=model, destination=catalog.destinations[model.destination],
        reserved_input_tokens=100, reserved_output_tokens=800, fields_sent={"pages": 1},
    )


def test_concurrent_reservations_never_exceed_a_limit(consented):
    db, _ = consented
    catalog = load_catalog()
    _, _, gate = governed_service(db, [], catalog=catalog, limits=DailyLimits(3, 10**6, 100, 10**7))
    results, start = [], threading.Barrier(8)

    def worker(n):
        start.wait()
        try:
            gate.authorize_attempt(_context(catalog, request_id=f"{n:032x}"))
            results.append("ok")
        except errors.AIUsageLimitError:
            results.append("limited")

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results.count("ok") == 3 and results.count("limited") == 5
    assert user_counter(db) == (3, 2700)
    assert db.scalar("SELECT COUNT(*) FROM ai_call_records") == 3


def test_reservation_failure_sends_nothing(consented):
    db, _ = consented
    service, seen, gate = governed_service(db, [ok_response()])

    def broken():
        raise RuntimeError("database unavailable")

    gate.session_factory = broken
    with pytest.raises(errors.AIUsageRecordingError):
        run(service)
    assert seen == []


# --- Completion exactly once -----------------------------------------------------------------


def test_second_reconciliation_changes_nothing(consented):
    db, _ = consented
    catalog = load_catalog()
    _, _, gate = governed_service(db, [], catalog=catalog)
    reservation = gate.authorize_attempt(_context(catalog))
    outcome = dict(transmitted="yes", outcome="ok", documented_rejection=False,
                   input_tokens=10, output_tokens=5, duration_ms=3)
    assert complete_call_record(reservation.record_id, session_factory=db.Immediate, now=NOW, **outcome) is True
    after_first = (user_counter(db), global_counter(db), db.rows("SELECT * FROM ai_call_records"))
    # The real completion path again, with different values: zero rows match, nothing changes.
    assert complete_call_record(reservation.record_id, session_factory=db.Immediate, now=NOW,
                                **{**outcome, "transmitted": "no", "input_tokens": 999}) is False
    assert (user_counter(db), global_counter(db), db.rows("SELECT * FROM ai_call_records")) == after_first
    assert user_counter(db) == (1, 15)


def test_crash_after_t1_keeps_the_estimate_and_recovery_completes_it_once(consented):
    db, _ = consented
    catalog = load_catalog()
    _, _, gate = governed_service(db, [], catalog=catalog)
    gate.authorize_attempt(_context(catalog))          # ... and the process "crashes" here
    assert user_counter(db) == (1, 900)
    assert recover_abandoned_calls(stale_after_minutes=60, session_factory=db.Immediate,
                                   now=NOW + timedelta(minutes=30)) == 0          # not stale yet
    assert recover_abandoned_calls(stale_after_minutes=60, session_factory=db.Immediate,
                                   now=NOW + timedelta(minutes=61)) == 1
    assert db.rows("SELECT status, transmitted, outcome, charged_requests, charged_tokens FROM ai_call_records") \
        == [("completed", "assumed", "abandoned", 1, 900)]
    assert user_counter(db) == (1, 900)                 # no counter change
    assert recover_abandoned_calls(stale_after_minutes=60, session_factory=db.Immediate,
                                   now=NOW + timedelta(hours=5)) == 0


def test_a_failed_completion_never_hides_the_result_or_charges_twice(consented, caplog):
    db, _ = consented
    service, _, gate = governed_service(db, [ok_response()])

    def failing_complete(*args, **kwargs):
        raise RuntimeError("disk full")

    gate.complete_attempt = failing_complete
    result = run(service)                                # the student still gets the result
    assert result.output.questions
    assert db.rows("SELECT status FROM ai_call_records") == [("authorized",)]
    assert user_counter(db) == (1, db.scalar(
        "SELECT reserved_input_tokens + reserved_output_tokens FROM ai_call_records"))
    assert "stays charged" in caplog.text


def test_completion_is_written_only_by_the_completion_function():
    """No other production module may move a call record to 'completed'."""
    offenders = []
    for path in BACKEND.rglob("*.py"):
        if "tests" in path.parts or "__pycache__" in path.parts:
            continue
        source = path.read_text(encoding="utf-8")
        writes_records = "update(AICallRecord)" in source or "update ai_call_records" in source.lower()
        if writes_records and path.name != "usage.py":
            offenders.append(path.name)
    assert offenders == []
    usage = (BACKEND / "modules" / "ai_governance" / "usage.py").read_text(encoding="utf-8")
    assert usage.count("update(AICallRecord)") == 1        # inside complete_in_session only


# --- Concurrency with the authorisation transaction ---------------------------------------


class Pause:
    """Holds T1 open at a named point until the test releases it."""

    def __init__(self, at):
        self.at, self.reached, self.release = at, threading.Event(), threading.Event()

    def __call__(self, name):
        if name == self.at:
            self.reached.set()
            assert self.release.wait(10)


def _authorize_in_thread(gate, context, outcome):
    def target():
        try:
            outcome.append(gate.authorize_attempt(context))
        except Exception as error:      # noqa: BLE001 - recorded for the assertion
            outcome.append(error)
    thread = threading.Thread(target=target)
    thread.start()
    return thread


def test_account_deletion_waits_for_t1_and_leaves_no_dangling_consent(consented):
    db, consent = consented
    catalog = load_catalog()
    pause = Pause("t1_before_commit")
    _, _, gate = governed_service(db, [], catalog=catalog, hooks=pause)
    outcome = []
    thread = _authorize_in_thread(gate, _context(catalog), outcome)
    assert pause.reached.wait(10)

    blocked = db.raw(timeout=0.2)
    with pytest.raises(Exception, match="locked"):
        blocked.execute("DELETE FROM users WHERE id = 7")      # waits for T1's write lock, gives up
    blocked.close()

    pause.release.set()
    thread.join()
    assert outcome[0].record_id is not None and outcome[0].decision.consent_id == consent.id

    with db.raw() as connection:
        connection.execute("DELETE FROM users WHERE id = 7")
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
    assert db.rows("SELECT user_id, consent_id, status FROM ai_call_records") == [(None, None, "authorized")]
    assert db.scalar("SELECT COUNT(*) FROM ai_consents") == 0
    assert db.scalar("SELECT COUNT(*) FROM ai_usage_user_counters") == 0
    assert global_counter(db) == (1, 900)


def test_revocation_during_t1_is_serialised_after_it(consented):
    db, consent = consented
    catalog = load_catalog()
    pause = Pause("t1_authorized")
    _, _, gate = governed_service(db, [], catalog=catalog, hooks=pause)
    outcome = []
    thread = _authorize_in_thread(gate, _context(catalog), outcome)
    assert pause.reached.wait(10)

    revocation = []
    revoker = threading.Thread(target=lambda: revocation.append(
        revoke_consent(user_id=7, consent_id=consent.id, now=NOW, session_factory=db.Immediate)))
    revoker.start()
    revoker.join(0.3)
    assert revoker.is_alive()            # blocked behind T1's write lock
    pause.release.set()
    thread.join()
    revoker.join()
    assert outcome[0].decision.consent_id == consent.id       # this one attempt was authorised
    assert revocation[0].end_reason == "revoked"
    gate.hooks = lambda name: None
    with pytest.raises(errors.DataPolicyConsentRequiredError):  # every later attempt is refused
        gate.authorize_attempt(_context(catalog, attempt_no=2))


def test_consent_removed_before_t1_means_nothing_is_sent(consented):
    db, _ = consented
    service, seen, _ = governed_service(db, [ok_response()])
    with db.raw() as connection:
        connection.execute("DELETE FROM ai_consents")
    with pytest.raises(errors.DataPolicyConsentRequiredError):
        run(service)
    assert seen == [] and records(db) == []


def test_foreign_key_safeguard_rolls_t1_back(consented):
    db, _ = consented
    catalog = load_catalog()
    _, _, gate = governed_service(db, [], catalog=catalog)
    original = gate.policy.authorize

    def authorize_with_missing_consent(**kwargs):
        from dataclasses import replace
        return replace(original(**kwargs), consent_id=999_999)

    gate.policy.authorize = authorize_with_missing_consent
    from sqlalchemy.exc import IntegrityError
    with pytest.raises(IntegrityError):
        gate.authorize_attempt(_context(catalog))
    assert records(db) == [] and user_counter(db) == (0, 0)
