"""
Local text-to-speech with Kokoro-82M (ONNX, via the kokoro-onnx package), on the CPU.

  * the model and voices files are read ONLY from configured local paths:
    this code never downloads anything;
  * the output is 16-bit mono WAV built in memory; nothing is written to disk;
  * English (lang "en-us"); one Kokoro voice per examiner (configuration).
The engine is loaded once, lazily; synthesis is serialised by a lock.
Piper is the documented fallback engine (README); it is not wired in CP13.
"""

import importlib.util
import threading
from pathlib import Path

from backend.voice.audio import to_wav
from backend.voice.interfaces import Availability, SpeechAudio, SpeechFailedError, VoiceUnavailableError


class KokoroTextToSpeech:
    name, is_local = "kokoro", True

    def __init__(self, model_path: str | None, voices_path: str | None, speed: float = 0.95):
        self.speed = speed
        self.model_path = Path(model_path) if model_path else None
        self.voices_path = Path(voices_path) if voices_path else None
        self._engine = None
        self._lock = threading.Lock()

    def availability(self) -> Availability:
        if importlib.util.find_spec("kokoro_onnx") is None:
            return Availability(False, "Speech synthesis (kokoro-onnx) is not installed on this server.")
        if self.model_path is None or self.voices_path is None:
            return Availability(False, "No speech-synthesis model is configured (VOICE_TTS_MODEL_PATH, VOICE_TTS_VOICES_PATH).")
        if not self.model_path.is_file() or not self.voices_path.is_file():
            return Availability(False, "The configured speech-synthesis model or voices file is missing.")
        return Availability(True)

    def _load(self):
        if self._engine is None:
            from kokoro_onnx import Kokoro
            self._engine = Kokoro(str(self.model_path), str(self.voices_path))
        return self._engine

    def synthesize(self, text: str, *, voice: str) -> SpeechAudio:
        availability = self.availability()
        if not availability.available:
            raise VoiceUnavailableError(availability.reason)
        with self._lock:
            try:
                samples, sample_rate = self._load().create(text, voice=voice, speed=self.speed, lang="en-us")
                return SpeechAudio(to_wav(samples, sample_rate))
            except Exception:
                raise SpeechFailedError() from None
