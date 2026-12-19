"""
Answers that give the examiner nothing to assess (2026-12-04). Pure, no AI.

"I don't know", "idk", "no idea", "umm", a blank or a one- or two-word reply is a
deterministic weak outcome. No model is asked, and the BKT learning bump is not applied.
Real but wrong answers still go to the AI evaluator, which can recognise partial reasoning
and honestly acknowledged limitations.
"""

import re

# Phrases that mean "I can't answer". Removed before counting what is left.
_NON_ANSWER_PHRASES = re.compile(
    r"\b(i\s*)?(do\s*n[o']?t|dont|do\s+not|did\s*n[o']?t|didnt|can\s*n[o']?t|cant|cannot)\s+"
    r"(really\s+)?(know|remember|recall|say|answer|tell|explain)\b"
    r"|\bi\s*dont\s*know\b|\bidont\s*know\b|\bidk\b|\bdunno\b|\bno\s+(idea|clue)\b|\bnot\s+sure\b"
    r"|\bno answer( given)?( in time)?\b|\bpass\b|\bskip\b|\bnext\s+question\b|\bwhat\s+the\s+(hell|heck)\b|\bno\s+comment\b",
    re.IGNORECASE)

# Filler and function words that carry no content on their own.
_FILLER = frozenset("""
um umm ummm uh uhh uhm hmm hm er erm ah oh well so like okay ok yeah yes no nope sorry honestly
really just i me my you it this that the a an of about much any anything very to and or but is am
was be sir maam professor please idea know sure thing things stuff what huh
""".split())

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
MIN_CONTENT_WORDS = 3


def is_non_answer(text: str | None) -> bool:
    """True when the answer has fewer than three content words once "I don't know"-style phrases are removed."""
    cleaned = _NON_ANSWER_PHRASES.sub(" ", (text or "").lower())
    content = [w for w in _WORD.findall(cleaned) if w not in _FILLER]
    return len(content) < MIN_CONTENT_WORDS


NON_ANSWER_FEEDBACK = (
    "There wasn't an answer to assess here. In your defence, even when you're unsure, reason it through: "
    "say what you did, why, and what you would check next.")
