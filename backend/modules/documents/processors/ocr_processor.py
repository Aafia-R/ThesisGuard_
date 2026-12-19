import shutil
import subprocess
from pathlib import Path

from backend.modules.documents.page_text import (
    MIN_NATIVE_CHARACTERS
)


# Possible values of page["ocr_status"]:
#   not_needed        - the page already has enough native PDF text
#   skipped_blank     - the page has no text, images or drawings at all
#   skipped_no_image  - no rendered page image was available to OCR
#   completed         - OCR ran successfully
#   unavailable       - OCR was needed but Tesseract could not be found
#   failed            - Tesseract ran but returned an error
#   timeout           - Tesseract took longer than the allowed time

OCR_TIMEOUT_SECONDS = 120


def resolve_tesseract_cmd(configured_cmd: str | None = None) -> str | None:
    """
    Find the Tesseract executable.

    1. Use the configured path (TESSERACT_CMD) when it points to a real file.
    2. Otherwise fall back to "tesseract" on the system PATH.
    3. Return None when Tesseract cannot be found at all.
    """

    if configured_cmd:
        configured_path = Path(configured_cmd)

        if configured_path.is_file():
            return str(configured_path)

    return shutil.which("tesseract")


def extract_text_from_image(
    image_path: Path,
    tesseract_cmd: str,
    language: str = "eng",
    timeout: int = OCR_TIMEOUT_SECONDS
) -> str:
    """
    Extract text from one page image using the local Tesseract executable.

    Raises RuntimeError when Tesseract reports an error and
    subprocess.TimeoutExpired when it runs for too long.
    """

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"OCR image does not exist: {image_path.name}"
        )

    result = subprocess.run(
        [
            tesseract_cmd,
            str(image_path),
            "stdout",
            "-l",
            language,
            "--psm",
            "3"
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Tesseract OCR failed: {result.stderr.strip()[:500]}"
        )

    return result.stdout.strip()


def ocr_scanned_pages(
    pages: list[dict],
    tesseract_cmd: str | None = None,
    min_native_characters: int = MIN_NATIVE_CHARACTERS,
    language: str = "eng"
) -> dict:
    """
    OCR pages whose native PDF text is missing or insufficient.

    Each page dictionary must contain "native_text" and may contain
    "is_blank" and "rendered_image". This function adds "ocr_text",
    "ocr_status" and "ocr_error" to every page. It does not decide which
    text is canonical; that is the job of page_text.choose_text_source().

    Each page is handled independently: if OCR is unavailable, fails or
    times out on one page, that page is marked accordingly and processing
    continues with the next page.
    """

    counts = {
        "ocr_page_count": 0,
        "ocr_skipped_page_count": 0,
        "blank_page_count": 0,
        "ocr_unavailable_page_count": 0,
        "ocr_failed_page_count": 0,
        "ocr_timeout_page_count": 0
    }

    for page in pages:
        native_text = page.get("native_text", "").strip()
        rendered_image = page.get("rendered_image")

        page["ocr_text"] = ""
        page["ocr_status"] = "not_needed"
        page["ocr_error"] = None

        if len(native_text) >= min_native_characters:
            continue

        # A genuinely empty page has nothing to read, so OCR is pointless.
        if page.get("is_blank", False):
            page["ocr_status"] = "skipped_blank"
            counts["blank_page_count"] += 1
            continue

        if not rendered_image:
            page["ocr_status"] = "skipped_no_image"
            counts["ocr_skipped_page_count"] += 1
            continue

        if tesseract_cmd is None:
            page["ocr_status"] = "unavailable"
            page["ocr_error"] = "Tesseract OCR is not installed or not configured."
            counts["ocr_unavailable_page_count"] += 1
            continue

        try:
            ocr_text = extract_text_from_image(
                Path(rendered_image),
                tesseract_cmd=tesseract_cmd,
                language=language
            )

        except subprocess.TimeoutExpired:
            page["ocr_status"] = "timeout"
            page["ocr_error"] = (
                f"OCR exceeded the {OCR_TIMEOUT_SECONDS} second limit."
            )
            counts["ocr_timeout_page_count"] += 1
            continue

        except (RuntimeError, OSError) as error:
            page["ocr_status"] = "failed"
            page["ocr_error"] = str(error)[:500]
            counts["ocr_failed_page_count"] += 1
            continue

        page["ocr_text"] = ocr_text
        page["ocr_status"] = "completed"
        counts["ocr_page_count"] += 1

    return {"pages": pages, **counts}
