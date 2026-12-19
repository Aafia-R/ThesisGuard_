"""
Transmission records: metadata only, minimal identity, every attempt counted.
"""

import json
import logging

import pytest

from backend.ai import errors
from backend.ai.service import Actor
from backend.policy import transmission
from backend.tests.ai_support import (
    PAGE_24, confidential_page, draft_input, make_service, output_json, question,
)

RUN = "test_question_draft"
USER_ID = 987654
SENTINELS = {
    "page": "SENTINEL-PAGE-TEXT-4417",
    "focus": "SENTINEL-FOCUS-TEXT-9921",
    "quote": "SENTINEL-QUOTE-TEXT-5113",
    "output": "SENTINEL-OUTPUT-TEXT-7782",
    "key": "SENTINEL-PSEUDONYM-KEY-3305",
}


def events(caplog):
    records = []
    for record in caplog.records:
        message = record.getMessage()
        if message.startswith("ai_event "):
            records.append(json.loads(message[len("ai_event "):]))
    return records


def sentinel_input():
    page_text = PAGE_24 + f"\nSENTINEL line: {SENTINELS['page']} {SENTINELS['quote']} appears here."
    return draft_input(pages=[confidential_page(24, page_text)], focus=f"Methodology {SENTINELS['focus']}")


def run_capturing(caplog, script, *, pseudonym_key=SENTINELS["key"], expect=None, **kwargs):
    service, fake = make_service(pseudonym_key=pseudonym_key, **kwargs)
    for item in script:
        if isinstance(item, Exception):
            fake.queue_error(item)
        else:
            fake.queue(item)
    with caplog.at_level(logging.DEBUG):
        if expect:
            with pytest.raises(expect):
                service.run_task(RUN, sentinel_input(), actor=Actor(USER_ID))
        else:
            service.run_task(RUN, sentinel_input(), actor=Actor(USER_ID))
    return events(caplog), caplog.text


def assert_no_content_or_identity(text):
    for value in SENTINELS.values():
        assert value not in text
    assert str(USER_ID) not in text
    assert "document:7" not in text and '"document_id"' not in text


def test_every_attempt_is_recorded_including_retries_and_repairs(caplog):
    good = output_json(question(reasoning=f"Reasoning {SENTINELS['output']}"))
    script = [
        errors.ProviderConnectionError(),                       # attempt 1 (initial, never sent)
        errors.ProviderUnavailableError(retry_safe=True),       # attempt 2 (retry, documented rejection)
        "not json " + SENTINELS["output"],                      # attempt 3 (retry, invalid)
        good,                                                   # attempt 4 (repair)
    ]
    records, text = run_capturing(caplog, script)

    attempts = [r for r in records if r["event"] == "ai_attempt"]
    assert [(a["attempt_no"], a["attempt_kind"], a["transmitted"], a["outcome"]) for a in attempts] == [
        (1, "initial", "no", "ai_provider_unreachable"),
        (2, "retry", "yes", "ai_provider_error"),
        (3, "retry", "yes", "ok"),
        (4, "repair", "yes", "ok"),
    ]
    assert len({r["request_id"] for r in records}) == 1          # one run, one correlation id
    result = [r for r in records if r["event"] == "ai_task_result"][0]
    assert (result["attempts"], result["repairs"], result["outcome"]) == (4, 1, "ok")
    assert result["semantic_support"] == "not_evaluated"
    assert_no_content_or_identity(text)


def test_failed_runs_are_still_recorded_without_content(caplog):
    records, text = run_capturing(
        caplog, [errors.ProviderAuthError()], expect=errors.ProviderAuthError
    )
    attempts = [r for r in records if r["event"] == "ai_attempt"]
    assert len(attempts) == 1 and attempts[0]["outcome"] == "ai_provider_error"
    assert [r for r in records if r["event"] == "ai_task_result"][0]["outcome"] == "ai_provider_error"
    assert_no_content_or_identity(text)


def test_policy_denial_records_a_decision_and_zero_attempts(caplog):
    service, fake = make_service(pseudonym_key=SENTINELS["key"])
    model = service.catalog.models["fake/structured"]
    service.catalog.models["fake/structured"] = model.__class__(**{**model.__dict__, "destination": "gemini_free"})
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(errors.DataPolicyDeniedError):
            service.run_task(RUN, sentinel_input(), actor=Actor(USER_ID))

    records = events(caplog)
    assert [r["event"] for r in records] == ["policy_decision"]
    assert records[0]["decision"] == "deny" and records[0]["reason"] == "class_not_allowed_in_profile"
    assert fake.requests == []
    assert_no_content_or_identity(caplog.text)


def test_fields_sent_are_names_and_sizes_only(caplog):
    records, _ = run_capturing(caplog, [output_json()])
    attempt = [r for r in records if r["event"] == "ai_attempt"][0]
    assert set(attempt["fields_sent"]) == {"focus_chars", "pages", "page_chars"}
    assert all(isinstance(v, int) for v in attempt["fields_sent"].values())


def test_user_pseudonym_is_stable_keyed_and_optional(caplog):
    records, _ = run_capturing(caplog, [output_json()])
    ref = records[0]["subject_ref"]
    assert ref == transmission.subject_ref(USER_ID, SENTINELS["key"])
    assert ref != transmission.subject_ref(USER_ID, "another-key")       # key rotation unlinks
    assert ref != transmission.subject_ref(USER_ID + 1, SENTINELS["key"])

    caplog.clear()
    records, _ = run_capturing(caplog, [output_json()], pseudonym_key=None)
    assert all("subject_ref" not in r for r in records)                  # no key: no user reference


def test_emit_drops_unknown_keys_and_redacts_content_like_values():
    record = transmission.emit(
        "ai_attempt", model="fake/structured", outcome="We surveyed 40 students at one university",
        prompt="secret prompt", fields_sent={"page chars with spaces": 3, "pages": 1},
    )
    assert "prompt" not in record
    assert record["outcome"] == transmission.REDACTED
    assert record["fields_sent"] == {transmission.REDACTED: 3, "pages": 1}
    assert record["model"] == "fake/structured"


def test_ambiguous_timeout_is_recorded_as_assumed_and_not_retried(caplog):
    records, text = run_capturing(
        caplog, [errors.ProviderTimeoutError("ReadTimeout"), output_json()], expect=errors.ProviderTimeoutError
    )
    attempts = [r for r in records if r["event"] == "ai_attempt"]
    assert [(a["transmitted"], a["outcome"]) for a in attempts] == [("assumed", "ai_timeout")]
    assert_no_content_or_identity(text)
