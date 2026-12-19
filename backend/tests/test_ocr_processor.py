import subprocess

from backend.modules.documents.processors import ocr_processor


def fake_image(tmp_path, name="page.png"):
    path = tmp_path / name
    path.write_bytes(b"fake image")
    return path


def test_ocr_skips_pages_with_enough_native_text(monkeypatch):
    def unexpected_ocr(*args, **kwargs):
        raise AssertionError("OCR should not run for this page.")

    monkeypatch.setattr(ocr_processor, "extract_text_from_image", unexpected_ocr)

    pages = [{
        "page_number": 1,
        "native_text": "This is already extractable native PDF text.",
        "rendered_image": "unused.png",
    }]

    result = ocr_processor.ocr_scanned_pages(pages, tesseract_cmd="tesseract")

    assert result["ocr_page_count"] == 0
    assert pages[0]["ocr_status"] == "not_needed"
    assert pages[0]["ocr_text"] == ""


def test_ocr_processes_scanned_pages(monkeypatch, tmp_path):
    image_path = fake_image(tmp_path)

    def fake_ocr(path, tesseract_cmd, language="eng"):
        assert path == image_path
        return "Recognized text from scanned thesis page."

    monkeypatch.setattr(ocr_processor, "extract_text_from_image", fake_ocr)

    pages = [{"page_number": 1, "native_text": "", "rendered_image": str(image_path)}]

    result = ocr_processor.ocr_scanned_pages(pages, tesseract_cmd="tesseract")

    assert result["ocr_page_count"] == 1
    assert pages[0]["ocr_status"] == "completed"
    assert pages[0]["ocr_text"] == "Recognized text from scanned thesis page."


def test_ocr_unavailable_is_recorded_per_page(monkeypatch, tmp_path):
    def unexpected_ocr(*args, **kwargs):
        raise AssertionError("OCR must not run without Tesseract.")

    monkeypatch.setattr(ocr_processor, "extract_text_from_image", unexpected_ocr)

    pages = [{"page_number": 1, "native_text": "Short", "rendered_image": str(fake_image(tmp_path))}]

    result = ocr_processor.ocr_scanned_pages(pages, tesseract_cmd=None)

    assert pages[0]["ocr_status"] == "unavailable"
    assert pages[0]["native_text"] == "Short"
    assert result["ocr_unavailable_page_count"] == 1


def test_ocr_error_and_timeout_affect_only_their_own_page(monkeypatch, tmp_path):
    images = [fake_image(tmp_path, name) for name in ["error.png", "slow.png", "good.png"]]

    def fake_ocr(path, tesseract_cmd, language="eng"):
        if path.name == "error.png":
            raise RuntimeError("Tesseract OCR failed: bad image")
        if path.name == "slow.png":
            raise subprocess.TimeoutExpired(cmd="tesseract", timeout=120)
        return "Recognised text from a good page."

    monkeypatch.setattr(ocr_processor, "extract_text_from_image", fake_ocr)

    pages = [
        {"page_number": number, "native_text": "", "rendered_image": str(path)}
        for number, path in enumerate(images, start=1)
    ]

    result = ocr_processor.ocr_scanned_pages(pages, tesseract_cmd="tesseract")

    assert [page["ocr_status"] for page in pages] == ["failed", "timeout", "completed"]
    assert "bad image" in pages[0]["ocr_error"]
    assert pages[2]["ocr_text"] == "Recognised text from a good page."
    assert result["ocr_failed_page_count"] == 1
    assert result["ocr_timeout_page_count"] == 1
    assert result["ocr_page_count"] == 1


def test_blank_pages_skip_ocr(monkeypatch):
    def unexpected_ocr(*args, **kwargs):
        raise AssertionError("Blank pages must not be OCR'd.")

    monkeypatch.setattr(ocr_processor, "extract_text_from_image", unexpected_ocr)

    pages = [{"page_number": 1, "native_text": "", "is_blank": True, "rendered_image": "x.png"}]

    result = ocr_processor.ocr_scanned_pages(pages, tesseract_cmd="tesseract")

    assert pages[0]["ocr_status"] == "skipped_blank"
    assert result["blank_page_count"] == 1


def test_resolve_tesseract_prefers_configured_path(monkeypatch, tmp_path):
    configured = tmp_path / "tesseract.exe"
    configured.write_bytes(b"")
    monkeypatch.setattr(ocr_processor.shutil, "which", lambda name: "C:/on/path/tesseract.exe")

    assert ocr_processor.resolve_tesseract_cmd(str(configured)) == str(configured)
    # A wrong configured path, or none at all, falls back to PATH.
    assert ocr_processor.resolve_tesseract_cmd(str(tmp_path / "missing.exe")) == "C:/on/path/tesseract.exe"
    assert ocr_processor.resolve_tesseract_cmd(None) == "C:/on/path/tesseract.exe"

    monkeypatch.setattr(ocr_processor.shutil, "which", lambda name: None)
    assert ocr_processor.resolve_tesseract_cmd(None) is None
