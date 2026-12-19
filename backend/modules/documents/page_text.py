"""
The canonical-text policy: which text represents a page.

Both the native PDF text and the OCR text are always stored separately.
This module decides, once, which of them is the page's *canonical* text
and records that decision as `text_source`. The canonical text itself is
never stored a third time; it is rebuilt from `text_source` when needed.

text_source values:
    native          - native extraction is the canonical text
    ocr             - OCR is the canonical text (native text was absent, or
                      OCR already contains it)
    native_and_ocr  - native text followed by OCR text, used only when each
                      contains words the other lacks (not duplicates)
    none            - the page has no usable text
"""

import re

# Version of THIS policy (choose_text_source + canonical_text). Every stored
# character offset (sections, chunks, evidence) indexes into the canonical
# text, so any change to how it is built must bump this number. It is part of
# the document's content fingerprint, so a bump marks all derived data stale.
CANONICAL_TEXT_VERSION = 1

# A page with at least this many native characters is considered
# sufficiently extracted: OCR is not run and native text is canonical.
MIN_NATIVE_CHARACTERS = 40

# OCR "contains" the native text when at least this share of the native
# words also appears in the OCR words.
OCR_COVERAGE_THRESHOLD = 0.8

NATIVE = "native"
OCR = "ocr"
NATIVE_AND_OCR = "native_and_ocr"
NONE = "none"

_WORD = re.compile(r"\w+")


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def ocr_covers_native(native_text: str, ocr_text: str) -> bool:
    native_words = _words(native_text)

    if not native_words:
        return True

    ocr_words = set(_words(ocr_text))
    found = sum(1 for word in native_words if word in ocr_words)

    return found / len(native_words) >= OCR_COVERAGE_THRESHOLD


def choose_text_source(native_text: str, ocr_text: str) -> str:
    native = native_text.strip()
    ocr = ocr_text.strip()

    if not native and not ocr:
        return NONE

    if not ocr:
        return NATIVE

    if not native:
        return OCR

    # Sufficient native extraction always wins.
    if len(native) >= MIN_NATIVE_CHARACTERS:
        return NATIVE

    # Native text is short. OCR read the whole rendered page, so it usually
    # contains the native text plus more. Never repeat the same words twice.
    if ocr_covers_native(native, ocr):
        return OCR

    return NATIVE_AND_OCR


def canonical_text(text_source: str, native_text: str, ocr_text: str) -> str:
    native = native_text.strip()
    ocr = ocr_text.strip()

    if text_source == NATIVE:
        return native
    if text_source == OCR:
        return ocr
    if text_source == NATIVE_AND_OCR:
        return f"{native}\n\n{ocr}"
    return ""
