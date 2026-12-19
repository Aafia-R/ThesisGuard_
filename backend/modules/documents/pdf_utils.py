from pathlib import Path

import fitz


def is_valid_pdf(file_path: Path) -> bool:
    """Check whether a file is a readable, non-empty PDF."""
    try:
        with fitz.open(file_path, filetype="pdf") as document:
            if document.is_encrypted or document.page_count == 0:
                return False

            for page in document:
                page.get_text()

            return True

    except Exception:
        return False
