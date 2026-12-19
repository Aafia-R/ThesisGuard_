"""
Provider schemas satisfy strict-mode rules, while the ORIGINAL pydantic model
remains the only authority on validity.
"""

import copy
import enum
from typing import Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend.ai.schema_dialects import STRICT_KEYWORDS, strip_optional_nulls, to_provider_schema
from backend.tests.ai_support import DraftOutput


class Level(str, enum.Enum):
    LOW = "low"
    HIGH = "high"


class Inner(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str = Field(min_length=3, max_length=20)
    weight: int | None = None                     # optional AND nullable
    tags: list[str] = Field(default_factory=list, max_length=3)   # optional, not nullable


class Outer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(max_length=50)                                  # required
    kind: Literal["a", "b"]                                            # enum (Literal)
    level: Level = Level.LOW                                           # enum, optional
    note: str | None                                                   # required but nullable
    inner: Inner                                                       # nested model
    items: list[Inner] = Field(min_length=1, max_length=2)             # array of objects
    maybe: Inner | None = None                                         # optional nested, nullable


def objects(schema):
    """Every object schema (with properties), including inside $defs."""
    found = []

    def walk(node):
        if isinstance(node, dict):
            if "properties" in node:
                found.append(node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(schema)
    return found


def keywords(schema):
    found = set()

    def walk(node, in_properties=False):
        if isinstance(node, dict):
            for key, value in node.items():
                if not in_properties:
                    found.add(key)
                walk(value, in_properties=key in ("properties", "$defs") and not in_properties)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(schema)
    return found


@pytest.mark.parametrize("model", [Outer, DraftOutput])
@pytest.mark.parametrize("mode", ["json_schema_strict", "json_schema"])
def test_every_object_requires_all_properties_and_forbids_extras(model, mode):
    schema = to_provider_schema(model, mode)
    for node in objects(schema):
        assert set(node["required"]) == set(node["properties"])
        assert node["additionalProperties"] is False
    assert "default" not in keywords(schema)


def test_converter_itself_adds_additional_properties_false():
    """Even for a model that does not forbid extras, the PROVIDER schema must."""

    class Permissive(BaseModel):
        name: str
        child: Inner | None = None

    original = Permissive.model_json_schema()
    assert "additionalProperties" not in original               # pydantic did not add it

    schema = to_provider_schema(Permissive, "json_schema_strict")
    for node in objects(schema):
        assert node["additionalProperties"] is False
        assert set(node["required"]) == set(node["properties"])


def test_strict_mode_keeps_only_supported_keywords_and_original_is_untouched():
    original = copy.deepcopy(Outer.model_json_schema())
    strict = to_provider_schema(Outer, "json_schema_strict")
    assert keywords(strict) <= STRICT_KEYWORDS
    assert "maxLength" not in keywords(strict)
    assert Outer.model_json_schema() == original                 # never modified in place

    loose = to_provider_schema(Outer, "json_schema")
    assert "maxLength" in keywords(loose)                         # non-strict keeps hints


def test_optional_fields_become_nullable_and_required_ones_do_not():
    properties = to_provider_schema(Outer, "json_schema_strict")["properties"]
    assert {"type": "null"} in properties["level"]["anyOf"]       # optional -> nullable
    assert "anyOf" not in properties["title"]                     # required stays as is
    assert {"type": "null"} in properties["note"]["anyOf"]        # nullable in original


def test_enum_and_literal_values_are_preserved():
    schema = to_provider_schema(Outer, "json_schema_strict")
    assert schema["properties"]["kind"]["enum"] == ["a", "b"]
    assert schema["$defs"]["Level"]["enum"] == ["low", "high"]


def valid():
    inner = {"label": "abc", "weight": None, "tags": None}         # provider-style nulls
    return {"title": "t", "kind": "a", "level": None, "note": None,
            "inner": inner, "items": [dict(inner)], "maybe": None}


def test_provider_style_nulls_validate_against_the_original_with_its_defaults():
    data = strip_optional_nulls(Outer, valid())
    result = Outer.model_validate(data)
    assert result.level is Level.LOW                              # default applied
    assert result.inner.tags == [] and result.items[0].tags == []  # nested and inside arrays
    assert result.inner.weight is None and result.maybe is None   # nullable keeps null
    assert result.note is None


@pytest.mark.parametrize("change", [
    lambda d: d.update(title="x" * 51),                           # maxLength still enforced
    lambda d: d.update(kind="c"),                                 # enum still enforced
    lambda d: d.update(extra="no"),                               # extra fields still forbidden
    lambda d: d.update(items=[]),                                 # minItems still enforced
    lambda d: d["inner"].update(label="ab"),                      # nested minLength still enforced
    lambda d: d.update(inner=None),                               # null for a REQUIRED field rejected
    lambda d: d.update(kind=None),
    lambda d: d["items"][0].update(label=None),
])
def test_original_rules_still_reject_invalid_data(change):
    data = valid()
    change(data)
    with pytest.raises(ValidationError):
        Outer.model_validate(strip_optional_nulls(Outer, data))


def test_no_schema_for_unstructured_modes():
    assert to_provider_schema(Outer, "json_object") is None
    assert to_provider_schema(Outer, "none") is None
