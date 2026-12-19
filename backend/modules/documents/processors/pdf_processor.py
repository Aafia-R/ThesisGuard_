import math
import time
from pathlib import Path

import fitz

from backend.config import settings
from backend.modules.documents.errors import NoExtractableTextError, PdfLimitError
from backend.modules.documents.processors.ocr_processor import (
    ocr_scanned_pages,
    resolve_tesseract_cmd
)
from backend.modules.documents.page_text import (
    NONE,
    canonical_text,
    choose_text_source
)
from backend.modules.documents.structure.layout import (
    extract_bookmarks,
    extract_layout_rows
)
from backend.modules.documents.processors.visual_asset_indexer import (
    build_visual_asset_index
)


def safe_render_dpi(page_rect, requested_dpi: int, max_pixels: int) -> int:
    """
    The render DPI for one page, lowered when needed so the image stays within
    max_pixels. A PDF can declare an enormous page (e.g. 200 x 200 inches); at
    150 DPI that would be a 30000 x 30000 image (about 2.7 GB of memory).
    """
    width_in = max(page_rect.width, 1) / 72
    height_in = max(page_rect.height, 1) / 72
    pixels = (width_in * requested_dpi) * (height_in * requested_dpi)
    if pixels <= max_pixels:
        return requested_dpi
    return max(1, int(requested_dpi * math.sqrt(max_pixels / pixels)))


def process_pdf(
    file_path: Path,
    output_dir: Path,
    render_dpi: int = 150
) -> dict:

    file_path = Path(file_path)
    output_dir = Path(output_dir)

    if not file_path.is_file():
        raise FileNotFoundError("The uploaded PDF file could not be found.")

    output_dir.mkdir(parents=True, exist_ok=True)

    images_dir = output_dir / "images"
    pages_dir = output_dir / "pages"

    images_dir.mkdir(parents=True, exist_ok=True)
    pages_dir.mkdir(parents=True, exist_ok=True)

    try:
        # The upload is untrusted: open it strictly as a PDF (never guess another
        # format). PyMuPDF does not run JavaScript, follow links or unpack embedded
        # files; embedded files are never extracted here.
        with fitz.open(file_path, filetype="pdf") as document:

            if document.is_encrypted or document.needs_pass:
                raise ValueError("Encrypted PDFs are not supported.")

            if document.page_count == 0:
                raise ValueError("The PDF contains no pages.")

            if document.page_count > settings.max_pdf_pages:
                raise PdfLimitError(
                    f"The PDF has too many pages (the limit is {settings.max_pdf_pages})."
                )

            deadline = time.monotonic() + settings.pdf_processing_max_seconds

            page_count = document.page_count
            metadata = document.metadata or {}

            extracted_images = {}
            processed_pages = []
            # Layout evidence for structure detection (used, then discarded).
            layout_rows = {}
            page_heights = {}
            bookmarks = extract_bookmarks(document)

            for page_number, page in enumerate(document, start=1):

                if time.monotonic() > deadline:
                    raise PdfLimitError(
                        "Reading this PDF took too long, so it was stopped. "
                        "Try exporting the thesis to PDF again, or compressing its images."
                    )

                page_text = page.get_text("text").strip()
                layout_rows[page_number] = extract_layout_rows(page)
                page_heights[page_number] = page.rect.height

                pixmap = page.get_pixmap(
                    dpi=safe_render_dpi(page.rect, render_dpi, settings.pdf_max_render_pixels),
                    alpha=False
                )

                page_image_path = (
                    pages_dir / f"page_{page_number:04d}.png"
                )

                pixmap.save(page_image_path)

                page_images = []

                for image_info in page.get_images(full=True):

                    xref = image_info[0]

                    if xref <= 0:
                        continue

                    if xref not in extracted_images:
                        # Size is read from the image's header BEFORE decoding it:
                        # a tiny compressed stream can expand to gigabytes (a
                        # "decompression bomb"). Too-large or too-many images are skipped.
                        declared_pixels = int(image_info[2] or 0) * int(image_info[3] or 0)
                        if (declared_pixels > settings.pdf_max_image_pixels
                                or len(extracted_images) >= settings.pdf_max_images):
                            continue

                        image_data = document.extract_image(xref)
                        extension = image_data["ext"]

                        image_path = (
                            images_dir / f"image_{xref}.{extension}"
                        )

                        image_path.write_bytes(image_data["image"])

                        extracted_images[xref] = {
                            "path": str(image_path),
                            "width": image_data["width"],
                            "height": image_data["height"],
                            "extension": extension
                        }

                    page_images.append({
                        "xref": xref,
                        **extracted_images[xref]
                    })

                # A page is genuinely blank only when it has no text,
                # no images (including inline images) and no vector
                # drawings such as charts, lines or diagram shapes.
                # Each check runs only if the previous one found nothing.
                is_blank = (
                    not page_text
                    and not page.get_image_info()
                    and not page.get_drawings()
                )

                processed_pages.append({
                    "page_number": page_number,
                    # The number printed on the page ("iv", "12"), when the
                    # PDF defines page labels; None otherwise.
                    "page_label": page.get_label() or None,
                    "native_text": page_text,
                    "is_blank": is_blank,
                    "rendered_image": str(page_image_path),
                    "rendered_image_width": pixmap.width,
                    "rendered_image_height": pixmap.height,
                    "images": page_images
                })

        tesseract_cmd = resolve_tesseract_cmd(settings.tesseract_cmd)

        ocr_result = ocr_scanned_pages(
            processed_pages,
            tesseract_cmd=tesseract_cmd
        )

        # Decide each page's canonical text once (see page_text.py).
        pages = []

        for page in processed_pages:
            text_source = choose_text_source(
                page["native_text"], page["ocr_text"]
            )
            pages.append({
                "page_number": page["page_number"],
                "page_label": page["page_label"],
                "native_text": page["native_text"],
                "ocr_text": page["ocr_text"].strip(),
                "ocr_status": page["ocr_status"],
                "ocr_error": page["ocr_error"],
                "is_blank": page["is_blank"],
                "text_source": text_source,
                "char_count": len(canonical_text(
                    text_source, page["native_text"], page["ocr_text"]
                )),
            })

        if all(page["text_source"] == NONE for page in pages):
            raise NoExtractableTextError(
                _no_text_message(ocr_result, page_count)
            )

        return {
            "page_count": page_count,
            "metadata": metadata,
            "render_dpi": render_dpi,
            "ocr_available": tesseract_cmd is not None,
            "image_count": len(extracted_images),
            # Page records: these become database rows.
            "pages": pages,
            # Visual assets: paths relative to output_dir.
            "visual_assets": build_visual_asset_index(
                processed_pages, base_dir=output_dir
            ),
            # Not stored anywhere; consumed by structure detection.
            "structure_input": {
                "layout_rows": layout_rows,
                "page_heights": page_heights,
                "bookmarks": bookmarks,
            },
            "ocr_counts": {
                key: value
                for key, value in ocr_result.items()
                if key != "pages"
            },
        }

    except fitz.FileDataError as error:
        raise ValueError(
            "The uploaded file is not a readable PDF."
        ) from error


def _no_text_message(ocr_result: dict, page_count: int) -> str:
    """Explain why a PDF produced no usable text."""

    if ocr_result["blank_page_count"] == page_count:
        return "The PDF contains no extractable text: every page is blank."

    if ocr_result["ocr_unavailable_page_count"] > 0:
        return (
            "The PDF contains no extractable text. It appears to be scanned, "
            "and OCR is not available. Install Tesseract OCR or set "
            "TESSERACT_CMD, then process the document again."
        )

    return (
        "The PDF contains no extractable text, and OCR could not "
        "recognise any text on its pages."
    )


def extract_pdf_text(file_path: Path) -> str:
    with fitz.open(file_path, filetype="pdf") as document:

        if document.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported.")

        return "\n\n".join(
            page.get_text("text").strip()
            for page in document
        )
