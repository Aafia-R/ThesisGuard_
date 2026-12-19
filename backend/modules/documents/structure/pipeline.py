"""
Builds detector input from either a fresh processing result or stored pages.

Both paths use page_text.canonical_text(), so section offsets always refer
to exactly the text that DocumentPage.text returns.
"""

from backend.modules.documents.page_text import canonical_text
from backend.modules.documents.structure.detector import detect_structure
from backend.modules.documents.structure.types import Bookmark, PageInput, SectionDraft


def inputs_from_page_records(records: list[dict], layout_rows: dict, heights: dict) -> list[PageInput]:
    return [
        PageInput(
            page_number=record["page_number"],
            text=canonical_text(record["text_source"], record["native_text"], record["ocr_text"]),
            text_source=record["text_source"],
            native_text=record["native_text"],
            layout_rows=layout_rows.get(record["page_number"]),
            height=heights.get(record["page_number"]),
        )
        for record in records
    ]


def inputs_from_stored_pages(pages, layout_rows: dict, heights: dict) -> list[PageInput]:
    return [
        PageInput(
            page_number=page.page_number,
            text=page.text,
            text_source=page.text_source,
            native_text=page.native_text,
            layout_rows=layout_rows.get(page.page_number),
            height=heights.get(page.page_number),
        )
        for page in pages
    ]


def run_detection(pages: list[PageInput], bookmarks: list[Bookmark]) -> list[SectionDraft]:
    return detect_structure(pages, bookmarks)
