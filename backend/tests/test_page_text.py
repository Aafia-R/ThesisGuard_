"""The canonical-text policy: one official text per page, never duplicated."""

import pytest

from backend.modules.documents import page_text

LONG_NATIVE = "3.1 Research design: a mixed-methods approach was selected."


@pytest.mark.parametrize(
    "native, ocr, expected_source, expected_text",
    [
        # Sufficient native extraction wins, even if OCR text exists.
        (LONG_NATIVE, "garbled 0CR versi0n", "native", LONG_NATIVE),
        # OCR failed / not run: short native text is still kept.
        ("Chapter 3", "", "native", "Chapter 3"),
        # Scanned page: no native text.
        ("", "Scanned methodology text.", "ocr", "Scanned methodology text."),
        # Short native text that OCR already contains: OCR only, no repeat.
        ("Chapter 3", "Chapter 3", "ocr", "Chapter 3"),
        ("Figure 2: Architecture", "Figure 2: Architecture\nAPI  DB  Worker", "ocr",
         "Figure 2: Architecture\nAPI  DB  Worker"),
        # Each source has words the other lacks: both, in order.
        ("Appendix B", "Survey questionnaire", "native_and_ocr",
         "Appendix B\n\nSurvey questionnaire"),
        # Nothing at all.
        ("   ", "", "none", ""),
    ],
)
def test_text_source_policy(native, ocr, expected_source, expected_text):
    source = page_text.choose_text_source(native, ocr)

    assert source == expected_source
    assert page_text.canonical_text(source, native, ocr) == expected_text


def test_ocr_coverage_ignores_case_and_punctuation():
    assert page_text.ocr_covers_native("CHAPTER 3.", "chapter 3 overview")
    assert not page_text.ocr_covers_native("Chapter 3 Results", "Results")
