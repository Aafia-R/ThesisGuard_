"""
Reads layout evidence from native PDF pages and bookmarks from the outline.

Only this module touches PyMuPDF. Layout rows are used during detection and
then discarded; they are never stored.
"""

import re
from pathlib import Path

from backend.modules.documents.structure.types import Bookmark, Fragment, LayoutRow

_BOLD_FONT = re.compile(r"bold|black|heavy|semibold|demi", re.IGNORECASE)


def _is_bold(span: dict) -> bool:
    return bool(span["flags"] & 16) or bool(_BOLD_FONT.search(span.get("font", "")))


def extract_layout_rows(page) -> list[LayoutRow]:
    """
    One LayoutRow per visual line. Text pieces that share a baseline (for
    example a heading number and its title placed apart, or table cells)
    become fragments of the same row.
    """
    import pymupdf

    # Without these flags PyMuPDF would include every image's raw bytes.
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    lines = []

    for block_index, block in enumerate(page.get_text("dict", flags=flags)["blocks"]):
        if block.get("type") != 0:
            continue

        for line in block["lines"]:
            spans = [span for span in line["spans"] if span["text"].strip()]
            if not spans:
                continue

            chars = sum(len(span["text"].strip()) for span in spans)
            lines.append({
                "block": block_index,
                "x0": line["bbox"][0], "y0": line["bbox"][1],
                "x1": line["bbox"][2], "y1": line["bbox"][3],
                "text": "".join(span["text"] for span in spans).strip(),
                "size": sum(span["size"] * len(span["text"].strip()) for span in spans) / chars,
                "bold": sum(len(span["text"].strip()) for span in spans if _is_bold(span)) / chars >= 0.8,
            })

    lines.sort(key=lambda item: (item["y0"], item["x0"]))
    grouped: list[list[dict]] = []

    for line in lines:
        if grouped:
            last = grouped[-1]
            top = max(item["y0"] for item in last)
            bottom = min(item["y1"] for item in last)
            overlap = min(bottom, line["y1"]) - max(top, line["y0"])
            height = min(line["y1"] - line["y0"], bottom - top) or 1
            if overlap > 0.5 * height:
                last.append(line)
                continue
        grouped.append([line])

    block_counts: dict[int, int] = {}
    for group in grouped:
        block = min(item["block"] for item in group)
        block_counts[block] = block_counts.get(block, 0) + 1

    rows = []
    for group in grouped:
        group.sort(key=lambda item: item["x0"])
        chars = sum(len(item["text"]) for item in group)
        rows.append(LayoutRow(
            text=" ".join(item["text"] for item in group),
            fragments=[Fragment(item["x0"], item["x1"], item["text"]) for item in group],
            y0=min(item["y0"] for item in group),
            y1=max(item["y1"] for item in group),
            size=sum(item["size"] * len(item["text"]) for item in group) / chars,
            bold=sum(len(item["text"]) for item in group if item["bold"]) / chars >= 0.8,
            block_rows=block_counts[min(item["block"] for item in group)],
        ))

    return rows


def extract_bookmarks(document) -> list[Bookmark]:
    bookmarks = []

    for level, title, page_number in document.get_toc(simple=True):
        if page_number >= 1 and title and title.strip():
            bookmarks.append(Bookmark(level, title.strip(), page_number))

    return bookmarks


def extract_document_layout(pdf_path: Path) -> tuple[dict, dict, list[Bookmark], int]:
    """Re-read layout and bookmarks from the (unchanging) uploaded PDF."""
    import pymupdf

    with pymupdf.open(pdf_path, filetype="pdf") as document:
        rows = {}
        heights = {}
        for page_number, page in enumerate(document, start=1):
            rows[page_number] = extract_layout_rows(page)
            heights[page_number] = page.rect.height
        return rows, heights, extract_bookmarks(document), document.page_count
