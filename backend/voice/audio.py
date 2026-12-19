"""Audio helpers: accepted recording formats and WAV encoding (pure, in memory)."""

import io
import wave

# Browser recording formats accepted for transcription (the codec parameter is
# ignored): Chrome/Edge/Firefox record WebM or Ogg with Opus, Safari records MP4/AAC.
ACCEPTED_TYPES = (
    "audio/webm", "audio/ogg", "audio/mp4", "audio/x-m4a", "audio/aac", "audio/mpeg", "audio/wav", "audio/x-wav",
)


def base_type(content_type: str | None) -> str:
    return (content_type or "").split(";", 1)[0].strip().lower()


def is_accepted(content_type: str | None) -> bool:
    return base_type(content_type) in ACCEPTED_TYPES


def to_wav(samples, sample_rate: int) -> bytes:
    """
    Mono float samples in [-1, 1] (a numpy array or any sequence) -> 16-bit
    PCM WAV bytes, entirely in memory.
    """
    try:
        import numpy as np
        array = np.clip(np.asarray(samples, dtype=np.float32).reshape(-1), -1.0, 1.0)
        pcm = (array * 32767.0).astype("<i2").tobytes()
    except ImportError:                                   # pragma: no cover - numpy is a dependency
        import array as arr
        pcm = arr.array("h", (int(max(-1.0, min(1.0, s)) * 32767) for s in samples)).tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(int(sample_rate))
        out.writeframes(pcm)
    return buffer.getvalue()


def wav_duration(data: bytes) -> float:
    with wave.open(io.BytesIO(data), "rb") as wav:
        return wav.getnframes() / float(wav.getframerate())
