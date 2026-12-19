"""
Local speech-to-text with faster-whisper (CTranslate2 Whisper), on the CPU.

  * the model is loaded ONLY from a local folder (local_files_only=True):
    this code can never download weights;
  * audio is decoded IN MEMORY (faster_whisper.decode_audio reads a file-like
    object via PyAV): nothing is written to disk;
  * the duration limit is checked on the decoded samples before the model runs;
  * English only (language="en"); the optional hints (the question being
    answered) go into Whisper's initial prompt to help with technical terms;
    they never leave this process.
The model is loaded once, lazily, and transcriptions are serialised by a lock
(a laptop CPU should run one at a time).
"""

import importlib.util
import io
import threading
from pathlib import Path

from backend.voice.interfaces import (
    AudioInvalidError, AudioTooLongError, Availability, Transcript, TranscriptionFailedError, TranscriptionRequest,
    VoiceUnavailableError)

SAMPLE_RATE = 16000
MAX_PROMPT_CHARS = 800


class FasterWhisperSpeechToText:
    name, is_local = "faster_whisper", True

    def __init__(self, model_path: str | None, compute_type: str = "int8", cpu_threads: int = 0):
        self.model_path = Path(model_path) if model_path else None
        self.compute_type, self.cpu_threads = compute_type, cpu_threads
        self._model = None
        self._lock = threading.Lock()

    def availability(self) -> Availability:
        if importlib.util.find_spec("faster_whisper") is None:
            return Availability(False, "Speech recognition (faster-whisper) is not installed on this server.")
        if self.model_path is None:
            return Availability(False, "No speech-recognition model is configured (VOICE_STT_MODEL_PATH).")
        if not (self.model_path / "model.bin").is_file():
            return Availability(False, "The configured speech-recognition model folder is missing or incomplete.")
        return Availability(True)

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            options = {"device": "cpu", "compute_type": self.compute_type, "local_files_only": True}
            if self.cpu_threads:
                options["cpu_threads"] = self.cpu_threads
            self._model = WhisperModel(str(self.model_path), **options)
        return self._model

    def transcribe(self, request: TranscriptionRequest) -> Transcript:
        availability = self.availability()
        if not availability.available:
            raise VoiceUnavailableError(availability.reason)
        from faster_whisper import decode_audio

        try:
            samples = decode_audio(io.BytesIO(request.audio), sampling_rate=SAMPLE_RATE)
        except Exception:
            raise AudioInvalidError() from None
        duration = len(samples) / SAMPLE_RATE
        if duration <= 0:
            raise AudioInvalidError()
        if duration > request.max_seconds:
            raise AudioTooLongError()
        prompt = " ".join(request.hints).strip()[:MAX_PROMPT_CHARS] or None
        with self._lock:
            try:
                model = self._load()
                segments, _info = model.transcribe(samples, language=request.language, initial_prompt=prompt,
                                                   beam_size=5, vad_filter=False, condition_on_previous_text=False)
                text = " ".join(segment.text.strip() for segment in segments).strip()
            except Exception:
                raise TranscriptionFailedError() from None
        return Transcript(text, round(duration, 2))
