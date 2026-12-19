"""
Tests for the real PDF processor (real PyMuPDF, real files on disk).
Only Tesseract is replaced, so these tests never depend on it being installed.
"""

from pathlib import Path

import pytest

from backend.modules.documents.errors import NoExtractableTextError
from backend.modules.documents.processors import ocr_processor, pdf_processor
from backend.tests.pdf_factory import make_pdf


TEXT = "Chapter 1 Introduction: this thesis studies viva preparation."


def write_pdf(tmp_path, pages) -> Path:
    path = tmp_path / "thesis.pdf"
    path.write_bytes(make_pdf(pages))
    return path


@pytest.fixture
def no_tesseract(monkeypatch):
    monkeypatch.setattr(
        pdf_processor, "resolve_tesseract_cmd", lambda configured: None
    )


def test_extracts_text_per_page_and_renders_every_page(tmp_path, no_tesseract):
    pdf = write_pdf(tmp_path, [{"text": TEXT}, {"text": TEXT.replace("1", "2")}])

    out = tmp_path / "out"
    result = pdf_processor.process_pdf(pdf, out)

    assert result["page_count"] == 2
    assert [page["native_text"][:9] for page in result["pages"]] == ["Chapter 1", "Chapter 2"]
    assert all(page["text_source"] == "native" for page in result["pages"])
    assert all(page["page_label"] is None for page in result["pages"])
    # Asset paths are relative to the output folder and point at real files.
    renders = [a for a in result["visual_assets"] if a["asset_type"] == "full_page_render"]
    assert [a["path"] for a in renders] == ["pages/page_0001.png", "pages/page_0002.png"]
    assert all((out / a["path"]).is_file() for a in renders)


def test_embedded_image_is_saved_once_and_indexed_per_page(tmp_path, no_tesseract):
    pdf = write_pdf(tmp_path, [
        {"text": TEXT, "image": True},
        {"text": TEXT, "image": True},
    ])

    out = tmp_path / "out"
    result = pdf_processor.process_pdf(pdf, out)

    embedded = [a for a in result["visual_assets"] if a["asset_type"] == "embedded_image"]
    renders = [a for a in result["visual_assets"] if a["asset_type"] == "full_page_render"]

    assert result["image_count"] == 1
    assert [a["page_number"] for a in embedded] == [1, 2]
    assert embedded[0]["path"] == embedded[1]["path"]
    assert embedded[0]["path"].startswith("images/")
    assert (out / embedded[0]["path"]).is_file()
    assert len(renders) == 2
    assert all(a["visual_category"] == "unclassified" for a in result["visual_assets"])


def test_drawing_only_page_is_not_treated_as_blank(tmp_path, no_tesseract):
    pdf = write_pdf(tmp_path, [{"text": TEXT}, {"drawing": True}])

    result = pdf_processor.process_pdf(pdf, tmp_path / "out")

    assert result["pages"][1]["is_blank"] is False
    assert result["pages"][1]["ocr_status"] == "unavailable"


def test_scanned_pdf_without_ocr_fails_with_clear_error(tmp_path, no_tesseract):
    pdf = write_pdf(tmp_path, [{"image": True}, {"image": True}])

    with pytest.raises(NoExtractableTextError, match="appears to be scanned"):
        pdf_processor.process_pdf(pdf, tmp_path / "out")


def test_scanned_page_uses_ocr_when_available(tmp_path, monkeypatch):
    monkeypatch.setattr(
        pdf_processor, "resolve_tesseract_cmd", lambda configured: "tesseract"
    )
    monkeypatch.setattr(
        ocr_processor,
        "extract_text_from_image",
        lambda path, tesseract_cmd, language="eng": "Text read from the scan.",
    )
    pdf = write_pdf(tmp_path, [{"image": True}])

    result = pdf_processor.process_pdf(pdf, tmp_path / "out")

    assert result["ocr_available"] is True
    assert result["pages"][0]["ocr_status"] == "completed"
    assert result["pages"][0]["text_source"] == "ocr"
    assert result["pages"][0]["ocr_text"] == "Text read from the scan."
