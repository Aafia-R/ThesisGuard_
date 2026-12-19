"""
Provider schemas vs application validation.

Two schemas with two different jobs:
  * the PROVIDER schema guides generation. It must satisfy the provider's
    structured-output rules: strict mode needs every property listed as
    required, `additionalProperties: false` on every object, and optional
    values expressed as nullable;
  * the ORIGINAL pydantic model alone decides what is valid. It is never
    modified, and every limit it defines (lengths, item counts, enums,
    extra-field rules) is still enforced on the response.

to_provider_schema() builds the provider schema from a deep copy of the
model's JSON schema. strip_optional_nulls() undoes the one transformation
that changes meaning: a field that was OPTIONAL (absent allowed) but not
NULLABLE in the original becomes "required but nullable" for the provider,
so a returned null for such a field is turned back into "absent" before
validation, letting the original default apply. A null anywhere else reaches
pydantic unchanged and is rejected if the original does not allow it.
"""

import copy
import types
import typing

from pydantic import BaseModel

# Keywords kept in STRICT provider schemas. Others (lengths, patterns, numeric
# bounds, formats, defaults) are dropped from the provider schema only;
# pydantic still enforces them.
STRICT_KEYWORDS = {
    "type", "properties", "required", "additionalProperties", "items",
    "enum", "anyOf", "$ref", "$defs", "description", "title", "const",
}


def _allows_null(schema: dict) -> bool:
    kind = schema.get("type")
    if kind == "null" or (isinstance(kind, list) and "null" in kind):
        return True
    return any(_allows_null(option) for option in schema.get("anyOf", []) if isinstance(option, dict))


def _convert(node, strict: bool):
    if isinstance(node, list):
        return [_convert(item, strict) for item in node]
    if not isinstance(node, dict):
        return node

    node = dict(node)
    node.pop("default", None)

    if "$defs" in node:
        node["$defs"] = {name: _convert(schema, strict) for name, schema in node["$defs"].items()}

    if "properties" in node:
        original_required = set(node.get("required", []))
        properties = {}
        for name, schema in node["properties"].items():
            converted = _convert(schema, strict)
            if name not in original_required and not _allows_null(converted):
                converted = {"anyOf": [converted, {"type": "null"}]}
            properties[name] = converted
        node["properties"] = properties
        node["required"] = list(properties)
        node["additionalProperties"] = False

    for key in ("items",):
        if key in node:
            node[key] = _convert(node[key], strict)
    if "anyOf" in node:
        node["anyOf"] = _convert(node["anyOf"], strict)

    if strict:
        node = {key: value for key, value in node.items() if key in STRICT_KEYWORDS}
    return node


def to_provider_schema(model: type[BaseModel], structured_output: str) -> dict | None:
    """The schema to send for a model's structured-output mode, or None."""
    if structured_output not in ("json_schema_strict", "json_schema"):
        return None
    original = copy.deepcopy(model.model_json_schema())
    return _convert(original, strict=structured_output == "json_schema_strict")


# --- Undoing "optional became nullable" before validation ---------------------


def _annotation_allows_none(annotation) -> bool:
    if annotation is type(None):
        return True
    origin = typing.get_origin(annotation)
    if origin is typing.Annotated:
        return _annotation_allows_none(typing.get_args(annotation)[0])
    if origin in (typing.Union, types.UnionType):
        return any(_annotation_allows_none(arg) for arg in typing.get_args(annotation))
    return False


def _descend(annotation, value):
    origin = typing.get_origin(annotation)
    if origin is typing.Annotated:
        return _descend(typing.get_args(annotation)[0], value)
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return strip_optional_nulls(annotation, value) if isinstance(value, dict) else value
    if origin in (list, tuple) and isinstance(value, list):
        args = typing.get_args(annotation)
        item = args[0] if args else typing.Any
        return [_descend(item, element) for element in value]
    if origin in (typing.Union, types.UnionType):
        for arg in typing.get_args(annotation):
            if isinstance(arg, type) and issubclass(arg, BaseModel) and isinstance(value, dict):
                return strip_optional_nulls(arg, value)
            if typing.get_origin(arg) in (list, tuple) and isinstance(value, list):
                return _descend(arg, value)
    return value


def strip_optional_nulls(model: type[BaseModel], data):
    if not isinstance(data, dict):
        return data
    result = dict(data)
    for name, field in model.model_fields.items():
        key = field.alias or name
        if key not in result:
            continue
        value = result[key]
        if value is None and not field.is_required() and not _annotation_allows_none(field.annotation):
            del result[key]
            continue
        result[key] = _descend(field.annotation, value)
    return result
