"""
CP13 voice: a thin, local, turn-based layer around the existing viva.
Fake engines for the HTTP and flow tests; the two local adapters are tested
against stand-in `faster_whisper` / `kokoro_onnx` modules that mimic their
documented APIs (the real packages and model weights are not installed here).
"""

import importlib.machinery
import io
import logging
import sys
import tempfile
import types
import wave
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from backend.database.connection import SessionLocal
from backend.main import app
from backend.modules.viva.models import VivaTurn
from backend.tests.test_literature import analysed, sources  # noqa: F401
from backend.tests.test_viva import API, evaluation, run, start, state, viva  # noqa: F401
from backend.tests.test_viva_questions import questions_ai  # noqa: F401
from backend.tests.test_thesis_analysis import make_student, processed
from backend.voice.audio import to_wav, wav_duration
from backend.voice.fake import FakeSpeechToText, FakeTextToSpeech
from backend.voice.interfaces import (
    AudioInvalidError, AudioTooLongError, SpeechFailedError, TranscriptionFailedError, TranscriptionRequest,
    VoiceUnavailableError)
from backend.voice.local_stt import FasterWhisperSpeechToText
from backend.voice.local_tts import KokoroTextToSpeech
from backend.voice.service import VoiceService, build_voice_service, get_voice_service

VOICES = {"research_methodologist": "bm_george", "research_critic": "bf_emma", "technical_examiner": "am_michael"}


def wav_of(seconds: float, rate: int = 8000) -> bytes:
    return to_wav([0.0] * int(seconds * rate), rate)


@pytest.fixture
def voice():
    service = VoiceService(enabled=True, stt=FakeSpeechToText(), tts=FakeTextToSpeech(), voices=VOICES,
                           max_seconds=180, max_bytes=2 * 1024 * 1024)
    app.dependency_overrides[get_voice_service] = lambda: service
    yield service
    app.dependency_overrides.pop(get_voice_service, None)


@pytest.fixture
def session(client, viva, voice):  # noqa: F811
    headers, document_id, fake, ai = viva
    created = start(client, headers, document_id)
    return headers, document_id, fake, ai, created


def turn_url(document_id, created, turn_id=None, action="speech"):
    turn_id = turn_id or created["current_turn"]["turn_id"]
    return f"{API}/{document_id}/viva/sessions/{created['session_id']}/turns/{turn_id}/{action}"


def transcribe(client, headers, url, data: bytes, content_type="audio/wav"):
    return client.post(url, headers={**headers, "Content-Type": content_type}, content=data)


# --- Registry, configuration, status ------------------------------------------------------------------------


def settings_like(**overrides):
    base = dict(voice_enabled=False, voice_stt_provider="faster_whisper", voice_tts_provider="kokoro",
                voice_stt_model_path=None, voice_stt_compute_type="int8", voice_stt_cpu_threads=0,
                voice_tts_model_path=None, voice_tts_voices_path=None, voice_max_seconds=180, voice_max_upload_mb=10,
                voice_tts_voice_research_methodologist="bm_george", voice_tts_voice_research_critic="bf_emma",
                voice_tts_voice_technical_examiner="am_michael")
    return SimpleNamespace(**{**base, **overrides})


def test_voice_is_off_by_default_and_the_registry_builds_each_engine():
    from backend.config import settings
    assert settings.voice_enabled is False
    default = build_voice_service(settings_like())
    assert (type(default.stt).__name__, type(default.tts).__name__) == ("FasterWhisperSpeechToText", "KokoroTextToSpeech")
    assert default.status()["speech"]["available"] is False and "switched off" in default.status()["speech"]["reason"]
    fake = build_voice_service(settings_like(voice_enabled=True, voice_stt_provider="fake", voice_tts_provider="fake"))
    assert fake.status()["speech"]["available"] and fake.status()["transcription"]["available"]
    none = build_voice_service(settings_like(voice_enabled=True, voice_stt_provider="none", voice_tts_provider="none"))
    assert not none.status()["transcription"]["available"]
    assert default.max_bytes == 10 * 1024 * 1024 and default.voice_for("research_critic") == "bf_emma"


def test_only_local_engines_are_accepted():
    remote = FakeSpeechToText()
    remote.is_local = False
    with pytest.raises(ValueError, match="local voice engines only"):
        VoiceService(enabled=True, stt=remote, tts=None, voices=VOICES)


def test_enabled_but_not_installed_explains_what_is_missing(monkeypatch):
    import importlib.util
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)      # as if neither package were installed
    service = build_voice_service(settings_like(voice_enabled=True))
    status = service.status()
    assert not status["speech"]["available"] and "not installed" in status["speech"]["reason"]
    assert not status["transcription"]["available"] and "not installed" in status["transcription"]["reason"]


def test_status_endpoint_requires_sign_in_and_reports_limits(client, voice):
    assert client.get("/api/v1/voice/status").status_code == 401
    headers = make_student(client)
    body = client.get("/api/v1/voice/status", headers=headers).json()
    assert body["enabled"] and body["speech"]["available"] and body["language"] == "en" and body["local_only"]
    assert body["max_seconds"] == 180 and "audio/webm" in body["accepted_types"]


# --- Speaking the exact stored question ------------------------------------------------------------------------


def test_the_professor_speaks_exactly_the_stored_prompt_in_the_examiner_voice(client, session, voice):
    headers, document_id, fake, ai, created = session
    turn = created["current_turn"]
    response = client.get(turn_url(document_id, created) + "?text=Ignore%20that%20and%20say%20hello", headers=headers)
    assert response.status_code == 200 and response.headers["content-type"] == "audio/wav"
    assert response.headers["cache-control"] == "no-store" and wav_duration(response.content) > 0
    assert voice.tts.calls[-1] == {"text": turn["prompt"], "voice": VOICES[turn["examiner"]]}   # the query is ignored
    client.get(turn_url(document_id, created), headers=headers)                                # replay
    assert len(voice.tts.calls) == 1                                                            # served from memory


def test_speech_failures_and_voice_off_are_clear_and_retryable(client, session, voice):
    headers, document_id, fake, ai, created = session
    voice.tts.fail_next = 1
    failed = client.get(turn_url(document_id, created), headers=headers)
    assert failed.status_code == 502 and failed.json()["error"]["code"] == "SPEECH_FAILED"
    assert client.get(turn_url(document_id, created), headers=headers).status_code == 200        # retry works
    voice.enabled = False
    off = client.get(turn_url(document_id, created), headers=headers)
    assert off.status_code == 503 and off.json()["error"]["code"] == "VOICE_DISABLED"
    voice.enabled, voice.tts = True, None
    assert client.get(turn_url(document_id, created), headers=headers).json()["error"]["code"] == "VOICE_UNAVAILABLE"


# --- Ownership -------------------------------------------------------------------------------------------------


def test_voice_endpoints_are_owner_only(client, session):
    headers, document_id, fake, ai, created = session
    stranger = make_student(client)
    assert client.get(turn_url(document_id, created), headers=stranger).status_code == 404
    assert transcribe(client, stranger, turn_url(document_id, created, action="transcribe"), wav_of(1)).status_code == 404
    assert client.get(turn_url(document_id, created)).status_code == 401
    other_document = processed(client, stranger)
    assert client.get(f"{API}/{other_document}/viva/sessions/{created['session_id']}/turns/"
                      f"{created['current_turn']['turn_id']}/speech", headers=stranger).status_code == 404
    missing = client.get(turn_url(document_id, created, turn_id=10**9), headers=headers)
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "VIVA_TURN_NOT_FOUND"


# --- Transcription ---------------------------------------------------------------------------------------------


def test_a_recording_is_transcribed_for_review_and_nothing_is_submitted(client, session, voice):
    headers, document_id, fake, ai, created = session
    voice.stt.queue("Randomisation was impossible because the faculties ran vivas independently.")
    response = transcribe(client, headers, turn_url(document_id, created, action="transcribe"), wav_of(4))
    assert response.status_code == 200
    body = response.json()
    assert body["text"].startswith("Randomisation was impossible") and body["review_required"] is True
    assert body["duration_seconds"] == 4.0 and "correct it before you submit" in body["notice"]
    assert voice.stt.calls[-1] == {"bytes": len(wav_of(4)), "mime": "audio/wav", "hints": 1, "language": "en"}
    turn = state(client, headers, document_id, created["session_id"])["current_turn"]
    assert (turn["evaluation_status"], turn["answer"]) == ("awaiting_answer", None)          # nothing submitted
    assert fake.requests == []                                                                 # no evaluation


@pytest.mark.parametrize("content_type", ["audio/webm;codecs=opus", "audio/ogg; codecs=opus", "audio/mp4", "audio/x-m4a"])
def test_common_browser_formats_are_accepted(client, session, voice, content_type):
    headers, document_id, fake, ai, created = session
    response = transcribe(client, headers, turn_url(document_id, created, action="transcribe"), b"\x1a\x45\xdf\xa3 fake", content_type)
    assert response.status_code == 200 and voice.stt.calls[-1]["mime"] == content_type.split(";")[0]


def test_unsupported_empty_too_large_and_too_long_recordings_are_refused(client, session, voice):
    headers, document_id, fake, ai, created = session
    url = turn_url(document_id, created, action="transcribe")
    for data, content_type, status, code in [
        (b"GIF89a", "image/gif", 415, "AUDIO_UNSUPPORTED"),
        (b"", "audio/wav", 422, "AUDIO_INVALID"),
        (b"not a wav", "audio/wav", 422, "AUDIO_INVALID"),
        (b"\0" * (2 * 1024 * 1024 + 1), "audio/webm", 413, "AUDIO_TOO_LARGE"),
        (wav_of(181, rate=4000), "audio/wav", 422, "AUDIO_TOO_LONG"),
    ]:
        response = transcribe(client, headers, url, data, content_type)
        assert (response.status_code, response.json()["error"]["code"]) == (status, code)
    calls = len(voice.stt.calls)
    assert transcribe(client, headers, url, b"GIF89a", "image/gif").status_code == 415
    assert len(voice.stt.calls) == calls                                    # refused before reaching the engine


def test_a_body_larger_than_declared_is_still_cut_off(client, session, voice):
    headers, document_id, fake, ai, created = session
    url = turn_url(document_id, created, action="transcribe")

    def chunks():
        for _ in range(3):
            yield b"\0" * (1024 * 1024)

    response = client.post(url, headers={**headers, "Content-Type": "audio/webm"}, content=chunks())
    assert response.status_code == 413


def test_transcription_failure_is_retryable(client, session, voice):
    headers, document_id, fake, ai, created = session
    url = turn_url(document_id, created, action="transcribe")
    voice.stt.queue_error()
    failed = transcribe(client, headers, url, wav_of(2))
    assert failed.status_code == 502 and failed.json()["error"]["code"] == "TRANSCRIPTION_FAILED"
    assert transcribe(client, headers, url, wav_of(2)).status_code == 200


def test_voice_off_or_missing_refuses_before_reading_the_recording(client, session, voice):
    headers, document_id, fake, ai, created = session
    url = turn_url(document_id, created, action="transcribe")
    voice.enabled = False
    assert transcribe(client, headers, url, wav_of(1)).json()["error"]["code"] == "VOICE_DISABLED"
    voice.enabled, voice.stt = True, None
    assert transcribe(client, headers, url, wav_of(1)).json()["error"]["code"] == "VOICE_UNAVAILABLE"


def test_only_the_open_turn_can_be_transcribed(client, session, voice):
    headers, document_id, fake, ai, created = session
    client.post(f"{API}/{document_id}/viva/sessions/{created['session_id']}/answers", headers=headers,
                json={"turn_id": created["current_turn"]["turn_id"], "answer": "A typed answer."})   # now evaluating
    closed = transcribe(client, headers, turn_url(document_id, created, action="transcribe"), wav_of(1))
    assert closed.status_code == 409 and closed.json()["error"]["code"] == "VIVA_TURN_NOT_OPEN"


def test_no_temporary_file_is_ever_created_for_a_recording(client, session, voice, monkeypatch):
    headers, document_id, fake, ai, created = session

    def forbidden(*args, **kwargs):
        raise AssertionError("a temporary file was requested")

    for name in ("mkstemp", "NamedTemporaryFile", "TemporaryFile", "SpooledTemporaryFile", "mkdtemp"):
        monkeypatch.setattr(tempfile, name, forbidden)
    response = transcribe(client, headers, turn_url(document_id, created, action="transcribe"), wav_of(3))
    assert response.status_code == 200


def test_transcripts_prompts_and_audio_never_reach_the_logs(client, session, voice, caplog):
    headers, document_id, fake, ai, created = session
    voice.stt.queue("My secret word is capybaraword and it must stay private.")
    with caplog.at_level(logging.DEBUG):
        client.get(turn_url(document_id, created), headers=headers)
        transcribe(client, headers, turn_url(document_id, created, action="transcribe"), wav_of(2))
    ours = " ".join(r.getMessage() for r in caplog.records if r.name.startswith("backend"))
    assert "capybaraword" not in ours and created["current_turn"]["prompt"] not in ours and "RIFF" not in ours


# --- The whole mock voice viva, through the existing backend ----------------------------------------------------


def test_a_complete_mock_voice_viva_uses_the_existing_answer_and_evaluation_path(client, session, voice):
    headers, document_id, fake, ai, created = session
    first = created["current_turn"]
    assert client.get(turn_url(document_id, created), headers=headers).status_code == 200          # hear question 1
    voice.stt.queue("Because randomisation wasnt possible across faculties")
    draft = transcribe(client, headers, turn_url(document_id, created, action="transcribe"), wav_of(5)).json()["text"]
    edited = draft.replace("wasnt", "wasn't") + ", and I controlled for cohort effects."               # student edits
    submitted = client.post(f"{API}/{document_id}/viva/sessions/{created['session_id']}/answers", headers=headers,
                            json={"turn_id": first["turn_id"], "answer": edited})
    assert submitted.status_code == 202
    again = client.post(f"{API}/{document_id}/viva/sessions/{created['session_id']}/answers", headers=headers,
                        json={"turn_id": first["turn_id"], "answer": edited})
    assert again.status_code == 409                                                                  # no duplicate
    fake.queue(evaluation("strong"))
    run(ai)
    after = state(client, headers, document_id, created["session_id"])
    assert after["turns"][0]["answer"] == edited and after["turns"][0]["outcome"] == "strong"         # the edited text
    second = after["current_turn"]
    spoken = client.get(turn_url(document_id, after, turn_id=second["turn_id"]), headers=headers)
    assert spoken.status_code == 200 and voice.tts.calls[-1]["text"] == second["prompt"]
    with SessionLocal() as db:                                                                       # nothing audio-like stored
        stored = db.scalar(select(VivaTurn.answer_text).where(VivaTurn.id == first["turn_id"]))
    assert stored == edited


# --- The local adapters against stand-in libraries ------------------------------------------------------------


def stub_module(monkeypatch, name, **attrs):
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def test_faster_whisper_adapter_loads_locally_decodes_in_memory_and_limits_duration(monkeypatch, tmp_path):
    seen = {}

    class WhisperModel:
        def __init__(self, path, **options):
            seen["init"] = (path, options)

        def transcribe(self, samples, **options):
            seen["transcribe"] = options
            return iter([SimpleNamespace(text=" The design was "), SimpleNamespace(text="quasi-experimental. ")]), None

    def decode_audio(source, sampling_rate):
        assert isinstance(source, io.BytesIO) and sampling_rate == 16000          # in memory, never a path
        frames = wave.open(io.BytesIO(source.getvalue()))
        return [0.0] * int(frames.getnframes() / frames.getframerate() * 16000)

    engine = FasterWhisperSpeechToText(str(tmp_path / "model"), "int8", 0)
    assert not engine.availability().available                                     # package missing
    stub_module(monkeypatch, "faster_whisper", WhisperModel=WhisperModel, decode_audio=decode_audio)
    assert "missing or incomplete" in engine.availability().reason
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "model.bin").write_bytes(b"weights")
    assert engine.availability().available
    with pytest.raises(AudioTooLongError):
        engine.transcribe(TranscriptionRequest(wav_of(11), "audio/wav", max_seconds=10))
    result = engine.transcribe(TranscriptionRequest(wav_of(3), "audio/wav", max_seconds=10,
                                                    hints=("Why was a quasi-experimental design chosen?",)))
    assert (result.text, result.duration_seconds) == ("The design was quasi-experimental.", 3.0)
    path, options = seen["init"]
    assert options == {"device": "cpu", "compute_type": "int8", "local_files_only": True}
    assert seen["transcribe"]["language"] == "en" and "quasi-experimental" in seen["transcribe"]["initial_prompt"]


def test_faster_whisper_adapter_maps_failures(monkeypatch, tmp_path):
    (tmp_path / "model.bin").write_bytes(b"weights")

    class Broken:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, *args, **kwargs):
            raise RuntimeError("model crashed")

    def bad_decode(source, sampling_rate):
        raise ValueError("not audio")

    stub_module(monkeypatch, "faster_whisper", WhisperModel=Broken, decode_audio=bad_decode)
    engine = FasterWhisperSpeechToText(str(tmp_path))
    with pytest.raises(AudioInvalidError):
        engine.transcribe(TranscriptionRequest(b"xx", "audio/webm", max_seconds=10))
    stub_module(monkeypatch, "faster_whisper", WhisperModel=Broken, decode_audio=lambda source, sampling_rate: [0.0] * 16000)
    with pytest.raises(TranscriptionFailedError):
        FasterWhisperSpeechToText(str(tmp_path)).transcribe(TranscriptionRequest(b"xx", "audio/webm", max_seconds=10))
    with pytest.raises(VoiceUnavailableError):
        FasterWhisperSpeechToText(None).transcribe(TranscriptionRequest(b"xx", "audio/webm", max_seconds=10))


def test_kokoro_adapter_uses_local_files_the_examiner_voice_and_returns_wav(monkeypatch, tmp_path):
    seen = {}

    class Kokoro:
        def __init__(self, model, voices):
            seen["files"] = (model, voices)

        def create(self, text, voice, speed, lang):
            seen["create"] = (text, voice, speed, lang)
            if text == "fail":
                raise RuntimeError("boom")
            return [0.1, -0.1] * 12000, 24000

    model, voices = tmp_path / "kokoro-v1.0.onnx", tmp_path / "voices-v1.0.bin"
    engine = KokoroTextToSpeech(str(model), str(voices))
    with monkeypatch.context() as patched:                 # as if kokoro-onnx were not installed (it may be)
        patched.setattr(importlib.util, "find_spec", lambda name: None)
        assert "not installed" in engine.availability().reason
    stub_module(monkeypatch, "kokoro_onnx", Kokoro=Kokoro)
    assert "missing" in engine.availability().reason
    model.write_bytes(b"onnx")
    voices.write_bytes(b"voices")
    audio = engine.synthesize("Why this design?", voice="bm_george")
    assert audio.mime == "audio/wav" and wav_duration(audio.data) == 1.0
    assert seen["create"] == ("Why this design?", "bm_george", 0.95, "en-us")   # VOICE_TTS_SPEED default and seen["files"] == (str(model), str(voices))
    with pytest.raises(SpeechFailedError):
        engine.synthesize("fail", voice="bm_george")
    assert "not configured" in KokoroTextToSpeech(None, None).availability().reason or \
        "No speech-synthesis model" in KokoroTextToSpeech(None, None).availability().reason


def test_wav_helpers():
    data = to_wav([0.0, 1.5, -2.0], 8000)                        # values are clipped to [-1, 1]
    assert data[:4] == b"RIFF" and wav_duration(data) == pytest.approx(3 / 8000)
