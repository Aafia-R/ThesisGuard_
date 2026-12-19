"""
Builds small, genuinely valid PDF files in memory for tests.

Each page is described by a dictionary:
    {"text": "...", "image": True, "drawing": True}
Every key is optional; an empty dictionary produces a blank page.
"""

import pymupdf


def _sample_image() -> pymupdf.Pixmap:
    """A tiny grey RGB image, standing in for a figure or a scanned page."""
    pixmap = pymupdf.Pixmap(
        pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 30), False
    )
    pixmap.clear_with(180)
    return pixmap


def make_pdf(pages: list[dict], page_labels: list[dict] | None = None) -> bytes:
    """page_labels uses PyMuPDF's set_page_labels() format (printed numbers)."""
    document = pymupdf.open()
    image = _sample_image()

    for spec in pages:
        page = document.new_page()

        if spec.get("text"):
            page.insert_text((72, 72), spec["text"])

        if spec.get("image"):
            page.insert_image(pymupdf.Rect(72, 100, 472, 400), pixmap=image)

        if spec.get("drawing"):
            # A vector shape, like a box in a flowchart.
            page.draw_rect(pymupdf.Rect(100, 100, 300, 200), color=(0, 0, 0))

    if page_labels:
        document.set_page_labels(page_labels)

    data = document.tobytes()
    document.close()
    return data


def make_valid_pdf() -> bytes:
    """A normal two-page text thesis."""
    return make_pdf([
        {"text": "Chapter 1 Introduction: this thesis studies viva preparation."},
        {"text": "Chapter 2 Methodology: a mixed-methods design was used here."},
    ])


def make_encrypted_pdf() -> bytes:
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), "Confidential thesis text.")
    data = document.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner-password",
        user_pw="user-password",
    )
    document.close()
    return data


# --- Structured thesis builder (Checkpoint 4) ------------------------------------
#
# Each page is a list of elements:
#   ("h", text, size)            bold heading of the given font size
#   ("hr", text, size)           regular-weight heading (not bold)
#   ("p", text)                  11 pt body line
#   ("bp", text)                 11 pt bold body line (bold paragraph text)
#   ("cap", text)                10 pt bold caption
#   ("row", [cells], bold)       table row: cells at fixed column positions
#   ("frag", [(x, text)], size, bold)   text pieces on one baseline
#   ("gap", points)              vertical space

COLUMNS = [72, 210, 330, 450]


def make_structured_pdf(
    pages: list[list[tuple]],
    toc: list[list] | None = None,
    running_header: str | None = None,
    page_numbers: bool = False,
) -> bytes:
    document = pymupdf.open()

    for page_index, elements in enumerate(pages, start=1):
        page = document.new_page()
        y = 80.0

        if running_header:
            page.insert_text((72, 30), running_header, fontsize=8, fontname="helv")
        if page_numbers:
            page.insert_text((295, 815), str(page_index), fontsize=9, fontname="helv")

        for element in elements:
            kind = element[0]
            if kind in ("h", "hr"):
                size = element[2]
                y += 14
                page.insert_text((72, y), element[1], fontsize=size,
                                 fontname="hebo" if kind == "h" else "helv")
                y += size * 1.5
            elif kind in ("p", "bp"):
                page.insert_text((72, y), element[1], fontsize=11,
                                 fontname="hebo" if kind == "bp" else "helv")
                y += 16.5
            elif kind == "cap":
                page.insert_text((72, y), element[1], fontsize=10, fontname="hebo")
                y += 16
            elif kind == "row":
                for x, cell in zip(COLUMNS, element[1]):
                    page.insert_text((x, y), cell, fontsize=11,
                                     fontname="hebo" if element[2] else "helv")
                y += 16.5
            elif kind == "frag":
                for x, text in element[1]:
                    page.insert_text((x, y), text, fontsize=element[2],
                                     fontname="hebo" if element[3] else "helv")
                y += element[2] * 1.5
            elif kind == "gap":
                y += element[1]

    if toc:
        document.set_toc(toc)

    data = document.tobytes()
    document.close()
    return data
