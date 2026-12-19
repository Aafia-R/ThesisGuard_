"""
Provider-independent voice contracts (like backend/ai/providers/base.py for
text models). Every engine says whether it is LOCAL: only local engines may
receive thesis-derived hints, and in CP13 only local engines exist.
"""

from dataclasses import dataclass, field
from typing import Protocol

from backend.shared.exceptions import AppException


@dataclass(frozen=True)
class Availability:
    available: bool
    reason: str | None = None          # student-safe explanation when unavailable


@dataclass(frozen=True)
class Transcript:
    text: str
    duration_seconds: float


@dataclass(frozen=True)
class SpeechAudio:
    data: bytes
    mime: str = "audio/wav"


@dataclass(frozen=True)
class TranscriptionRequest:
    audio: bytes                       # never written to disk by ThesisGuard
    mime: str
    max_seconds: int
    language: str = "en"
    hints: tuple[str, ...] = field(default_factory=tuple)   # local engines only


class SpeechToText(Protocol):
    name: str
    is_local: bool

    def availability(self) -> Availability: ...

    def transcribe(self, request: TranscriptionRequest) -> Transcript: ...


class TextToSpeech(Protocol):
    name: str
    is_local: bool

    def availability(self) -> Availability: ...

    def synthesize(self, text: str, *, voice: str) -> SpeechAudio: ...


# --- Errors: the app's usual {"error": {...}} envelope; never contain content -------------------------


class VoiceError(AppException):
    code, status, message = "VOICE_ERROR", 500, "Voice failed."

    def __init__(self, message: str | None = None, *, details: dict | None = None):
        super().__init__(code=self.code, message=message or self.message, status_code=self.status, details=details)


class VoiceDisabledError(VoiceError):
    code, status = "VOICE_DISABLED", 503
    message = "Voice is switched off on this server. You can still answer by typing."


class VoiceUnavailableError(VoiceError):
    code, status = "VOICE_UNAVAILABLE", 503
    message = "Voice is not set up on this server yet. You can still answer by typing."


class AudioUnsupportedError(VoiceError):
    code, status = "AUDIO_UNSUPPORTED", 415
    message = "This recording format isn't supported. Please try another browser, or type your answer."


class AudioTooLargeError(VoiceError):
    code, status = "AUDIO_TOO_LARGE", 413
    message = "The recording is too large. Please keep your answer under three minutes."


class AudioTooLongError(VoiceError):
    code, status = "AUDIO_TOO_LONG", 422
    message = "The recording is longer than the limit. Please keep your answer under three minutes."


class AudioInvalidError(VoiceError):
    code, status = "AUDIO_INVALID", 422
    message = "The recording could not be read. Please record again, or type your answer."


class TranscriptionFailedError(VoiceError):
    code, status = "TRANSCRIPTION_FAILED", 502
    message = "Your answer could not be transcribed this time. Please try again, or type your answer."


class SpeechFailedError(VoiceError):
    code, status = "SPEECH_FAILED", 502
    message = "The question could not be read aloud this time. The text is shown on screen."
