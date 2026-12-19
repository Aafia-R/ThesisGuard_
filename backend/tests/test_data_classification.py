"""Data classes: strictest wins, derived text inherits, declarations never lower."""

import dataclasses
import re
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from backend.ai.evidence import SuppliedPage
from backend.shared.data_classification import (
    AvailabilityDeclaration,
    ClassifiedText,
    DataClass,
    combine,
    document_data_class,
    strictest,
)

BACKEND = Path(__file__).resolve().parents[1]


def test_strictness_order_and_strictest():
    assert DataClass.SYNTHETIC < DataClass.PUBLIC_VERIFIED < DataClass.PERSONAL < DataClass.CONFIDENTIAL
    assert strictest(DataClass.SYNTHETIC, DataClass.CONFIDENTIAL, DataClass.PERSONAL) is DataClass.CONFIDENTIAL
    with pytest.raises(ValueError):
        strictest()


def test_derived_text_keeps_its_source_class():
    title = ClassifiedText.confidential("Adaptive viva preparation with BKT", "document:7/title")

    keywords = [title.derive(word, "keyword") for word in ("adaptive", "viva", "BKT")]
    summary = title.derive("A thesis about viva preparation.", "ai_summary")
    query = combine(keywords, "adaptive viva BKT", "search_query")

    assert all(k.data_class is DataClass.CONFIDENTIAL for k in keywords)
    assert summary.data_class is DataClass.CONFIDENTIAL
    assert query.data_class is DataClass.CONFIDENTIAL
    assert "keyword" in keywords[0].origin and "title" not in keywords[0].text


def test_combine_takes_the_strictest_source():
    answer = ClassifiedText.personal("My sample was small because...", "answer:1")
    page = ClassifiedText.confidential("We surveyed 40 students", "document:7/page:24")
    assert combine([answer], "x", "t").data_class is DataClass.PERSONAL
    assert combine([answer, page], "x", "t").data_class is DataClass.CONFIDENTIAL


def test_classified_text_is_immutable():
    text = ClassifiedText.confidential("secret", "o")
    with pytest.raises(dataclasses.FrozenInstanceError):
        text.data_class = DataClass.SYNTHETIC


def test_published_declaration_never_lowers_the_effective_class():
    for declaration in AvailabilityDeclaration:
        assert document_data_class(declaration) is DataClass.CONFIDENTIAL

    class Page:
        document_id, page_number, text = 7, 3, "Published thesis page text"

    page = SuppliedPage.from_document_page(Page(), AvailabilityDeclaration.DECLARED_PUBLISHED)
    assert page.data_class is DataClass.CONFIDENTIAL


def test_instance_of_prevents_dict_coercion_into_a_lower_class():
    from pydantic import InstanceOf

    class Safe(BaseModel):
        text: InstanceOf[ClassifiedText]

    with pytest.raises(ValidationError):
        Safe(text={"text": "thesis", "data_class": 0, "origin": "x"})


def _production_sources():
    for path in BACKEND.rglob("*.py"):
        if "tests" in path.parts or "__pycache__" in path.parts:
            continue
        yield path, path.read_text(encoding="utf-8")


def test_production_code_cannot_create_lower_classes():
    """
    Only data_classification.py may construct ClassifiedText directly, and no
    production code may refer to SYNTHETIC or PUBLIC_VERIFIED (there is no
    verification or declassification process yet). evidence.py builds pages
    through document_data_class(), which is always CONFIDENTIAL.
    """
    allowed_direct = {"data_classification.py", "evidence.py", "selfcheck.py"}
    # selfcheck.py is the mock-only diagnostic command: its single page is
    # invented synthetic text, never thesis data (see test_ai_providers.py).
    # That same page is the ONLY content livecheck.py may send to a real
    # provider, after --confirm-live (see test_livecheck.py); livecheck.py
    # takes the class from the content and never assigns one itself.
    allowed_synthetic = {"data_classification.py", "selfcheck.py"}
    offenders = []
    for path, source in _production_sources():
        if path.name not in allowed_direct and re.search(r"\bClassifiedText\(", source):
            offenders.append(f"{path.name}: direct ClassifiedText(...)")
        if path.name not in allowed_synthetic and re.search(r"DataClass\.(SYNTHETIC|PUBLIC_VERIFIED)", source):
            offenders.append(f"{path.name}: uses a lower data class")
        if path.name == "selfcheck.py" and "PUBLIC_VERIFIED" in source:
            offenders.append("selfcheck.py: may only use SYNTHETIC")
    assert offenders == []
