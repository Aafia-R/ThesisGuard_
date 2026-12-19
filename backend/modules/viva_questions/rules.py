"""
Deterministic checks on grounded candidates (after AIService grounding).

Grounding already dropped every candidate with an unlocated thesis quote, an
unsupplied work label, a full-text basis, an abstract quote not in the
abstract, or an author-year citation in its free text. These rules add:
  * definition / recall questions are dropped ("What is ...", "Define ...",
    "What does ... mean", "Explain the term ...", "List ...", "Name ...");
  * the question must end with "?";
  * at least one thesis quote must have been located (grounding sets offsets).
Caps (candidates, answer points, follow-ups, references) are enforced by the
output schema; duplicates are left to the CSP selector, which excludes them.

remove_internal_labels(): the prompt's source labels (D1, W2, ...) and page
references belong in the evidence fields only. A bracket that contains nothing
but labels supplied in THAT call, with optional pages, e.g. "(D1, p. 6)",
"[W2]", "(see D1, pages 4-5; W1)", is removed from the student-facing text.
Anything else, e.g. "(D1 receptor)" or "vitamin D3", is left unchanged.
"""

import re
from collections import Counter

_PAGE = r"(?:p{1,2}\.?|pages?)\s*\d{1,4}(?:\s*[-–]\s*\d{1,4})?"
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([?.,;:!])")
_SPACES = re.compile(r"[ \t  ]{2,}")


def _label_group(labels: set[str]) -> re.Pattern | None:
    if not labels:
        return None
    label = "(?:" + "|".join(re.escape(l) for l in sorted(labels, key=len, reverse=True)) + r")\b"
    reference = rf"(?:see\s+)?{label}(?:\s*,?\s*{_PAGE})?"
    return re.compile(rf"\s*[\(\[]\s*{reference}(?:\s*[,;]\s*{reference})*\s*[\)\]]", re.IGNORECASE)


def remove_internal_labels(text: str, labels: set[str]) -> tuple[str, int]:
    """(cleaned text, number of label brackets removed). Never changes text without such a bracket."""
    pattern = _label_group(labels)
    if pattern is None or not text:
        return text, 0
    cleaned, count = pattern.subn("", text)
    if not count:
        return text, 0
    cleaned = _SPACES.sub(" ", _SPACE_BEFORE_PUNCT.sub(r"\1", cleaned)).strip()
    return cleaned, count

DEFINITIONAL = re.compile(
    r"^\s*(what\s+(is|are)\s+(a|an|the)?\s*[\w-]+(\s+[\w-]+){0,3}\s*\?$|define\b|give\s+(a|the)\s+definition|"
    r"explain\s+(the\s+)?(term|meaning|definition)\b|what\s+does\s+.+\s+mean\b|list\b|name\b)",
    re.IGNORECASE)


# A note to the examiner ("Ask how the instrument was validated", "Probe whether ...") is not
# something an examiner says to the student. Only direct questions are ever asked.
INSTRUCTION = re.compile(
    r"^\s*(ask|probe|explore|discuss|challenge|press|query|request|check|examine|investigate|clarify|"
    r"follow[\s-]?up|have the (student|candidate)|get the (student|candidate)|invite the (student|candidate))\b",
    re.IGNORECASE)


def is_askable(text: str) -> bool:
    """A direct question to the student: ends with '?' and is not an instruction to the examiner."""
    text = (text or "").strip()
    return len(text) >= 10 and text.endswith("?") and not INSTRUCTION.search(text)


def askable_follow_ups(follow_ups) -> list[tuple[int, str]]:
    """(stored index, text) of the follow-ups that may be asked, in order."""
    return [(index, text.strip()) for index, text in enumerate(follow_ups or []) if is_askable(text)]


def check(candidates) -> tuple[list, Counter]:
    kept, dropped = [], Counter()
    for candidate in candidates:
        text = candidate.text.strip()
        if DEFINITIONAL.search(text):
            dropped["definitional"] += 1
        elif not is_askable(text):
            dropped["not_a_question"] += 1
        elif not any(ev.start_offset is not None for ev in candidate.thesis_evidence):
            dropped["no_located_thesis_quote"] += 1
        else:
            kept.append(candidate)
    return kept, dropped
