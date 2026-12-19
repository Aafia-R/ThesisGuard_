"""
VoiceService: the one place voice policy is enforced.

  * off unless VOICE_ENABLED; each engine reports its own availability
    (package installed, model files present) with a student-safe reason;
  * a registry maps configuration names to engines; ONLY local engines are
    registered in CP13 (no cloud adapter exists), and hints derived from the
    thesis are passed only to engines that declare themselves local;
  * accepted recording types, size and duration limits;
  * text to speak comes from the caller (the viva route reads the turn's
    stored prompt; the browser can never supply it);
  * a small in-memory cache of synthesized prompts makes "replay" instant;
    it lives only in this process (no disk), holds at most CACHE_ENTRIES items;
  * logs carry ids, sizes, durations and codes only: never audio,
    transcripts, prompts or thesis text.
"""

import hashlib
import logging
import threading
from collections import OrderedDict
from functools import lru_cache

from backend.voice.audio import ACCEPTED_TYPES, base_type, is_accepted
from backend.voice.fake import FakeSpeechToText, FakeTextToSpeech
from backend.voice.speech_text import for_speech
from backend.voice.interfaces import (
    AudioInvalidError, AudioTooLargeError, AudioUnsupportedError, SpeechAudio, SpeechFailedError, SpeechToText,
    TextToSpeech, Transcript, TranscriptionFailedError, TranscriptionRequest, VoiceDisabledError, VoiceError,
    VoiceUnavailableError)

logger = logging.getLogger(__name__)

CACHE_ENTRIES = 24
INFLIGHT_WAIT_SECONDS = 120
LANGUAGE = "en"


def _stt_registry(settings) -> dict:
    from backend.voice.local_stt import FasterWhisperSpeechToText
    return {
        "faster_whisper": lambda: FasterWhisperSpeechToText(settings.voice_stt_model_path,
                                                            settings.voice_stt_compute_type,
                                                            settings.voice_stt_cpu_threads),
        "fake": FakeSpeechToText,
        "none": lambda: None,
    }


def _tts_registry(settings) -> dict:
    from backend.voice.local_tts import KokoroTextToSpeech
    return {
        "kokoro": lambda: KokoroTextToSpeech(settings.voice_tts_model_path, settings.voice_tts_voices_path,
                                             speed=getattr(settings, "voice_tts_speed", 0.95)),
        "fake": FakeTextToSpeech,
        "none": lambda: None,
    }


class VoiceService:
    def __init__(self, *, enabled: bool, stt: SpeechToText | None, tts: TextToSpeech | None, voices: dict[str, str],
                 max_seconds: int = 180, max_bytes: int = 10 * 1024 * 1024, answer_time_limit_seconds: int = 300):
        for engine in (stt, tts):
            if engine is not None and not engine.is_local:
                raise ValueError("CP13 allows local voice engines only")
        self.enabled, self.stt, self.tts, self.voices = enabled, stt, tts, dict(voices)
        self.max_seconds, self.max_bytes = max_seconds, max_bytes
        self.answer_time_limit_seconds = answer_time_limit_seconds
        self._cache: OrderedDict = OrderedDict()
        self._cache_lock = threading.Lock()
        # Clips being synthesised right now: a second request for the same clip waits for
        # the first instead of synthesising it again (prefetch + the browser's request).
        self._inflight: dict = {}

    # --- status -------------------------------------------------------------------------------------------

    def _engine_status(self, engine) -> dict:
        if not self.enabled:
            return {"available": False, "reason": VoiceDisabledError.message}
        if engine is None:
            return {"available": False, "reason": "This voice feature is not configured on this server."}
        availability = engine.availability()
        return {"available": availability.available, "reason": availability.reason}

    def status(self) -> dict:
        return {
            "enabled": self.enabled,
            "speech": self._engine_status(self.tts),
            "transcription": self._engine_status(self.stt),
            "language": LANGUAGE,
            "max_seconds": self.max_seconds,
            "answer_time_limit_seconds": self.answer_time_limit_seconds,
            "max_bytes": self.max_bytes,
            "accepted_types": list(ACCEPTED_TYPES),
            "local_only": True,
        }

    def _require(self, engine):
        if not self.enabled:
            raise VoiceDisabledError()
        if engine is None:
            raise VoiceUnavailableError()
        availability = engine.availability()
        if not availability.available:
            raise VoiceUnavailableError(availability.reason)
        return engine

    # --- speech -------------------------------------------------------------------------------------------

    def voice_for(self, examiner: str) -> str:
        return self.voices.get(examiner) or next(iter(self.voices.values()))

    def speak(self, text: str, *, examiner: str) -> SpeechAudio:
        engine = self._require(self.tts)
        voice = self.voice_for(examiner)
        # The screen shows the stored question; the voice reads a cleaned copy without
        # citations, page references, markdown or symbols (speech_text.for_speech).
        text = for_speech(text)
        key = (hashlib.sha256(text.encode("utf-8")).hexdigest(), voice)
        with self._cache_lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached
            pending = self._inflight.get(key)
            if pending is None:
                pending = self._inflight[key] = threading.Event()
                owner = True
            else:
                owner = False
        if not owner:
            pending.wait(timeout=INFLIGHT_WAIT_SECONDS)
            with self._cache_lock:
                cached = self._cache.get(key)
            if cached is not None:
                return cached
        try:
            audio = engine.synthesize(text, voice=voice)
        except VoiceError:
            raise
        except Exception:
            raise SpeechFailedError() from None
        finally:
            if owner:
                with self._cache_lock:
                    self._inflight.pop(key, None)
                pending.set()
        with self._cache_lock:
            self._cache[key] = audio
            while len(self._cache) > CACHE_ENTRIES:
                self._cache.popitem(last=False)
        return audio

    def prefetch(self, text: str, *, examiner: str) -> None:
        """
        Start synthesising a question in the background, so it is ready (cached) when the
        browser asks for it. Does nothing when speech is off, unavailable or already cached.
        """
        if not self.enabled or self.tts is None or not text:
            return
        try:
            if not self.tts.availability().available:
                return
        except Exception:
            return

        def run():
            try:
                self.speak(text, examiner=examiner)
            except Exception:                      # the browser's own request reports any error
                pass

        threading.Thread(target=run, name="voice-prefetch", daemon=True).start()

    def warm_up(self) -> None:
        """Load the speech models in the background at startup, so the first question isn't slow."""
        if not self.enabled:
            return

        def run():
            try:
                if self.tts is not None and self.tts.availability().available:
                    clip = self.tts.synthesize("Good morning.", voice=next(iter(self.voices.values())))
                    if self.stt is not None and self.stt.availability().available:
                        self.transcribe(clip.data, clip.mime)
                logger.info("Voice models loaded.")
            except Exception:
                logger.info("Voice warm-up skipped (a model could not be loaded yet).")

        threading.Thread(target=run, name="voice-warm-up", daemon=True).start()

    # --- transcription ------------------------------------------------------------------------------------

    def require_transcription(self) -> None:
        """Refuse early (off / not installed) before a recording is even read."""
        self._require(self.stt)

    def check_upload(self, content_type: str | None, size: int) -> None:
        if not is_accepted(content_type):
            raise AudioUnsupportedError()
        if size > self.max_bytes:
            raise AudioTooLargeError()
        if size == 0:
            raise AudioInvalidError()

    def transcribe(self, audio: bytes, content_type: str, *, hints: tuple[str, ...] = ()) -> Transcript:
        engine = self._require(self.stt)
        self.check_upload(content_type, len(audio))
        request = TranscriptionRequest(audio=audio, mime=base_type(content_type), max_seconds=self.max_seconds,
                                       language=LANGUAGE, hints=hints if engine.is_local else ())
        try:
            return engine.transcribe(request)
        except VoiceError:
            raise
        except Exception:
            raise TranscriptionFailedError() from None


def build_voice_service(settings) -> VoiceService:
    stt_factory = _stt_registry(settings).get(settings.voice_stt_provider)
    tts_factory = _tts_registry(settings).get(settings.voice_tts_provider)
    if stt_factory is None or tts_factory is None:
        raise ValueError("unknown voice provider")
    voices = {
        "research_methodologist": settings.voice_tts_voice_research_methodologist,
        "research_critic": settings.voice_tts_voice_research_critic,
        "technical_examiner": settings.voice_tts_voice_technical_examiner,
    }
    return VoiceService(enabled=settings.voice_enabled, stt=stt_factory(), tts=tts_factory(), voices=voices,
                        max_seconds=settings.voice_max_seconds, max_bytes=settings.voice_max_upload_mb * 1024 * 1024,
                        answer_time_limit_seconds=getattr(settings, "answer_time_limit_seconds", 300))


@lru_cache(maxsize=1)
def _production_voice_service() -> VoiceService:
    from backend.config import settings
    return build_voice_service(settings)


def get_voice_service() -> VoiceService:
    """FastAPI dependency (tests override it). Building it never loads a model."""
    return _production_voice_service()
