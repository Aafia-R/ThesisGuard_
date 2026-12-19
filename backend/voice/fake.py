"""
Fake voice engines: deterministic, offline, for tests and for a full MOCK
voice viva on a laptop without any model (VOICE_*_PROVIDER=fake).

  FakeTextToSpeech  returns a short, quiet WAV whose length follows the text
  FakeSpeechToText  returns a scripted transcript (a queue; or a default
                    sentence) after checking the duration limit like a real
                    engine. A real WAV is measured; other formats use
                    `assumed_seconds`.
Neither stores audio. They record only metadata of their calls (sizes,
voices, hint counts), never content, so tests can prove what was asked.
"""

import math
from collections import deque

from backend.voice.audio import base_type, to_wav, wav_duration
from backend.voice.interfaces import (
    AudioInvalidError, AudioTooLongError, Availability, SpeechAudio, Transcript, TranscriptionFailedError,
    TranscriptionRequest)

DEFAULT_TRANSCRIPT = "This is a sample transcribed answer from the demo speech engine. Please edit it before submitting."


class FakeTextToSpeech:
    name, is_local = "fake", True

    def __init__(self):
        self.calls: list[dict] = []          # {"text": ..., "voice": ...}: tests verify the EXACT prompt
        self.fail_next = 0

    def availability(self) -> Availability:
        return Availability(True)

    def synthesize(self, text: str, *, voice: str) -> SpeechAudio:
        self.calls.append({"text": text, "voice": voice})
        if self.fail_next:
            self.fail_next -= 1
            raise RuntimeError("fake synthesis failure")
        rate = 16000
        seconds = min(8.0, 0.4 + len(text) / 60.0)
        samples = [0.05 * math.sin(2 * math.pi * 220 * n / rate) for n in range(int(rate * seconds))]
        return SpeechAudio(to_wav(samples, rate))


class FakeSpeechToText:
    name, is_local = "fake", True

    def __init__(self, assumed_seconds: float = 12.0):
        self.script: deque = deque()
        self.calls: list[dict] = []          # metadata only: bytes, mime, hint count, language
        self.assumed_seconds = assumed_seconds

    def queue(self, text: str) -> None:
        self.script.append(text)

    def queue_error(self) -> None:
        self.script.append(TranscriptionFailedError())

    def availability(self) -> Availability:
        return Availability(True)

    def transcribe(self, request: TranscriptionRequest) -> Transcript:
        self.calls.append({"bytes": len(request.audio), "mime": request.mime, "hints": len(request.hints),
                           "language": request.language})
        if not request.audio:
            raise AudioInvalidError()
        if base_type(request.mime) in ("audio/wav", "audio/x-wav"):
            try:
                duration = wav_duration(request.audio)
            except Exception:
                raise AudioInvalidError() from None
        else:
            duration = self.assumed_seconds
        if duration > request.max_seconds:
            raise AudioTooLongError()
        outcome = self.script.popleft() if self.script else DEFAULT_TRANSCRIPT
        if isinstance(outcome, Exception):
            raise outcome
        return Transcript(outcome, round(duration, 2))
