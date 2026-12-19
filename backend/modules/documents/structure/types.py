"""Plain data passed between the structure-detection stages."""

from dataclasses import dataclass, field

# heading_text_source: where the heading's text was read
NATIVE = "native"
OCR = "ocr"
BOOKMARK = "bookmark"

# detection_source: what produced the section
NATIVE_LAYOUT = "native_layout"
OCR_TEXT = "ocr_text"
COMBINED = "combined"          # bookmark corroborated by matching page text
BOOKMARK_ONLY = "bookmark"

# The only permitted (heading_text_source, detection_source) pairs.
# Mirrored by a CHECK constraint in the database.
ALLOWED_PROVENANCE = {
    (NATIVE, NATIVE_LAYOUT),
    (OCR, OCR_TEXT),
    (NATIVE, COMBINED),
    (OCR, COMBINED),
    (BOOKMARK, BOOKMARK_ONLY),
}

MIN_CONFIDENCE = 0.35       # candidates below this are dropped
UNCERTAIN_BELOW = 0.6       # stored, but flagged is_uncertain
OCR_CONFIDENCE_CAP = 0.6    # text-only evidence is never "certain"


@dataclass
class Fragment:
    x0: float
    x1: float
    text: str


@dataclass
class LayoutRow:
    """One visual line of a native PDF page (fragments sharing a baseline)."""

    text: str
    fragments: list[Fragment]
    y0: float
    y1: float
    size: float          # character-weighted font size
    bold: bool           # at least 80% of characters bold
    block_rows: int      # rows in the same PyMuPDF text block


@dataclass
class PageInput:
    page_number: int
    text: str                         # canonical page text (DocumentPage.text)
    text_source: str                  # native / ocr / native_and_ocr / none
    native_text: str
    layout_rows: list[LayoutRow] | None
    height: float | None


@dataclass
class Bookmark:
    level: int
    title: str
    page_number: int


@dataclass
class SectionDraft:
    level: int
    title: str
    numbering: str | None
    numbering_style: str | None
    start_page: int
    start_offset: int
    heading_text_source: str
    detection_source: str
    confidence_score: float
    offset_exact: bool
    evidence: list[str] = field(default_factory=list)
    section_type: str | None = None
    style_key: tuple | None = None
    end_page: int = 0
    end_offset: int = 0
    position: int = 0
    parent_index: int | None = None   # index into the final list
