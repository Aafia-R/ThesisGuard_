"""
Recognises heading numbering in many conventions:

    1  /  1.2  /  1.2.3          decimal          (depth = number of parts)
    Chapter 3 / CHAPTER III /
    Chapter Three / Part II      chapter_word
    Appendix B / Annex 2         appendix
    IV.  /  IV)                  roman            (punctuation required)
    A.  /  B)                    letter           (punctuation required)

Punctuation is required after roman numerals and letters so ordinary
sentences ("I think...", "A study...") are not mistaken for numbering.
"""

import re
from dataclasses import dataclass

DECIMAL = "decimal"
CHAPTER_WORD = "chapter_word"
APPENDIX = "appendix"
ROMAN = "roman"
LETTER = "letter"

_NUMBER_WORDS = (
    "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    "thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty"
)
_SEP = r"[\s\.:\-–—]*"

_CHAPTER = re.compile(
    rf"^(chapter|part)\s+([0-9]{{1,3}}|[ivxlc]{{1,7}}|{_NUMBER_WORDS})\b{_SEP}(.*)$",
    re.IGNORECASE,
)
_APPENDIX = re.compile(
    rf"^(appendix|annex|annexure)\s+([A-Z]|[0-9]{{1,2}}|[IVX]{{1,4}})\b{_SEP}(.*)$",
    re.IGNORECASE,
)
_DECIMAL = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,4})\.?(?:\s+|\s*[\-–—:]\s*)(\S.*)$")
_DECIMAL_ONLY = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,4})\.?$")
_ROMAN = re.compile(r"^([IVXLC]{1,7})[\.\)]\s+(\S.*)$")
_ROMAN_VALID = re.compile(r"^M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$")
_LETTER = re.compile(r"^([A-Z])[\.\)]\s+(\S.*)$")


@dataclass
class Numbering:
    kind: str
    label: str
    depth: int
    title: str      # heading text after the numbering (may be empty)


def parse_numbering(text: str) -> Numbering | None:
    text = text.strip()

    match = _CHAPTER.match(text)
    if match:
        return Numbering(CHAPTER_WORD, match.group(2), 1, match.group(3).strip())

    match = _APPENDIX.match(text)
    if match:
        return Numbering(APPENDIX, match.group(2).upper(), 1, match.group(3).strip())

    match = _DECIMAL.match(text)
    if match and match.group(2)[0].isalpha():
        label = match.group(1)
        return Numbering(DECIMAL, label, label.count(".") + 1, match.group(2).strip())

    match = _DECIMAL_ONLY.match(text)
    if match:
        label = match.group(1)
        return Numbering(DECIMAL, label, label.count(".") + 1, "")

    match = _ROMAN.match(text)
    if match and _ROMAN_VALID.match(match.group(1)):
        return Numbering(ROMAN, match.group(1), 1, match.group(2).strip())

    match = _LETTER.match(text)
    if match:
        return Numbering(LETTER, match.group(1), 1, match.group(2).strip())

    return None
