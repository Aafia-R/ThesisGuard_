"""
CP13 voice: a thin, LOCAL, turn-based input/output layer around the viva.

  * text-to-speech speaks the EXACT stored prompt of a viva turn, in the
    voice of that turn's examiner (the browser never sends text to speak);
  * speech-to-text turns the student's recorded answer into text that the
    student REVIEWS AND EDITS before submitting it through the existing
    answer endpoint (no second evaluation path).

Voice never selects, words or evaluates questions. Only local engines exist
(faster-whisper, Kokoro), so no audio or thesis content leaves the machine;
raw recordings are never stored.
"""
