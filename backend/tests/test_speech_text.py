"""
The examiner's voice reads a cleaned copy of the question (2026-12-04): no source labels,
page references, citations, markdown, URLs or symbols read out literally. Pure functions.
"""

import pytest

from backend.modules.viva_questions import tasks as question_tasks
from backend.voice.fake import FakeTextToSpeech
from backend.voice.service import VoiceService
from backend.voice.speech_text import for_speech


@pytest.mark.parametrize("written, spoken", [
    # Plain questions are left exactly as they are.
    ("Why did you choose a one-group design rather than a randomised trial?",
     "Why did you choose a one-group design rather than a randomised trial?"),
    # Source labels and page references are dropped.
    ("You report a large gain [D1] on p. 8. Why is that enough?", "You report a large gain. Why is that enough?"),
    ("How did you validate the instrument (pp. 12-13)?", "How did you validate the instrument?"),
    ("Why rely on (D2) alone?", "Why rely on alone?"),
    # Citations.
    ("How does this differ from (Smith et al., 2020)?", "How does this differ from?"),
    ("Smith et al. (2020) found the opposite. Why?", "Smith and colleagues found the opposite. Why?"),
    # Statistics and symbols are spelled out.
    ("Is r = 0.46 with p < .001 enough?", "Is r equals 0.46 with p less than point zero zero one enough?"),
    ("Why ~40% and not more?", "Why about 40 percent and not more?"),
    ("What would n ≥ 100 change?", "What would n greater than or equal to 100 change?"),
    ("Why α = .05?", "Why alpha equals point zero five?"),
    # Abbreviations.
    ("Why not, e.g., a control group vs. a waitlist?", "Why not, for example, a control group versus a waitlist?"),
    # Markdown, bullets, URLs.
    ("- **Why** did you skip the pilot?", "Why did you skip the pilot?"),
    ("Did you read https://example.org/paper before choosing this?", "Did you read before choosing this?"),
    ("Why §3.2 and/or a pilot?", "Why section 3.2 or a pilot?"),
])
def test_written_questions_become_speakable(written, spoken):
    assert for_speech(written) == spoken


def test_nothing_is_ever_emptied():
    assert for_speech("[D1]") == "[D1]"      # cleaning would leave nothing: the original is kept
    assert for_speech("") == ""


def test_the_voice_service_speaks_the_cleaned_copy():
    tts = FakeTextToSpeech()
    service = VoiceService(enabled=True, stt=None, tts=tts, voices={"research_critic": "af_bella"},
                           max_seconds=60, max_bytes=1024)
    service.speak("Why is r = 0.46 enough [D1]?", examiner="research_critic")
    assert tts.calls[-1]["text"] == "Why is r equals 0.46 enough?"


def test_the_question_prompt_asks_for_spoken_examiner_style():
    text = question_tasks._instructions("methodology")(None)
    assert "read ALOUD" in text and "second person" in text
    assert "'The thesis states'" in text                              # named as an opening to avoid
    assert all(name in text for name in ("research_methodologist", "research_critic", "technical_examiner"))


# --- prefetch: the next question's audio is ready sooner (2026-12-04) ---------------------------

import threading  # noqa: E402
import time  # noqa: E402


class SlowTTS(FakeTextToSpeech):
    def synthesize(self, text, *, voice):
        time.sleep(0.2)
        return super().synthesize(text, voice=voice)


def service_with(tts):
    return VoiceService(enabled=True, stt=None, tts=tts, voices={"research_critic": "af_bella"},
                        max_seconds=60, max_bytes=1024)


def test_prefetch_fills_the_cache_and_a_concurrent_request_does_not_synthesise_twice():
    tts = SlowTTS()
    service = service_with(tts)
    service.prefetch("Why this design?", examiner="research_critic")
    time.sleep(0.05)                                    # prefetch is synthesising now
    audio = service.speak("Why this design?", examiner="research_critic")   # waits for it
    assert audio.data and len(tts.calls) == 1


def test_parallel_requests_share_one_synthesis():
    tts = SlowTTS()
    service = service_with(tts)
    results = []
    threads = [threading.Thread(target=lambda: results.append(service.speak("Why?  Really why?", examiner="research_critic")))
               for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 3 and len(tts.calls) == 1


def test_prefetch_does_nothing_when_voice_is_off():
    tts = FakeTextToSpeech()
    service = VoiceService(enabled=False, stt=None, tts=tts, voices={"research_critic": "af_bella"},
                           max_seconds=60, max_bytes=1024)
    service.prefetch("Why?", examiner="research_critic")
    time.sleep(0.05)
    assert tts.calls == []


@pytest.mark.parametrize("written, spoken", [
    # Mixed-case technical terms get a phonetic spelling (espeak read "DDoS" as "dee doo ess").
    ("How would you stop a DDoS attack?", "How would you stop a dee-doss attack?"),
    ("Is a DoS case covered?", "Is a doss case covered?"),
    ("Why IoT sensors?", "Why I O T sensors?"),
    ("Why SQL and not NoSQL?", "Why sequel and not no sequel?"),
    # Other all-capital acronyms are spelled letter by letter, unless said as a word.
    ("How does your IDS compare with an LSTM?", "How does your I D S compare with an L S T M?"),
    ("Is SCADA traffic different, and did NASA data help?", "Is SCADA traffic different, and did NASA data help?"),
    # Single capitals and ordinary words are untouched; only whole words match.
    ("I think A is fine.", "I think A is fine."),
    ("Why the DDoS-like pattern, and is k-NN enough?", "Why the dee-doss-like pattern, and is K nearest neighbours enough?"),
])
def test_technical_terms_are_pronounceable(written, spoken):
    assert for_speech(written) == spoken
