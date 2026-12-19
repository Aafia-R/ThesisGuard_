"""
Output validation: turn a model's raw text into a validated output model.

Tolerates the most common harmless formatting (markdown code fences, a short
preamble before the JSON object, and since CP14 one leading closed
<think>...</think> block from a reasoning model) but nothing else: the JSON must match the
task's output model exactly (extra fields forbidden, enums and limits
enforced). On failure, a repair message is built from the validation errors
only (field locations and messages), never echoing content back.
"""

import json
import re

from pydantic import BaseModel, ValidationError

from backend.ai.errors import AIInvalidOutputError
from backend.ai.schema_dialects import strip_optional_nulls


_LEADING_THINK = re.compile(r"\A\s*<think>.*?</think>", re.DOTALL)


def strip_leading_think(text: str) -> str:
    """
    CP14: remove ONE leading, closed <think>...</think> block. Some local
    reasoning models put their thinking into the content even when asked not
    to; its braces would otherwise confuse the JSON extraction below. An
    unclosed block or one anywhere else is left alone (no guessing), and
    whatever remains is validated exactly as before.
    """
    return _LEADING_THINK.sub("", text, count=1)


def extract_json_object(text: str) -> dict:
    stripped = strip_leading_think(text).strip()

    if stripped.startswith("```"):
        lines = stripped.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()

    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        start, end = stripped.find("{"), stripped.rfind("}")
        if start < 0 or end <= start:
            raise AIInvalidOutputError("response contains no JSON object") from None
        try:
            value = json.loads(stripped[start:end + 1])
        except json.JSONDecodeError:
            raise AIInvalidOutputError("response is not valid JSON") from None

    if not isinstance(value, dict):
        raise AIInvalidOutputError("response JSON is not an object")
    return value


class OutputValidationFailure(AIInvalidOutputError):
    def __init__(self, errors: list[str]):
        super().__init__("output does not match schema")
        self.errors = errors


def validate_output(text: str, output_model: type[BaseModel]) -> BaseModel:
    try:
        data = extract_json_object(text)
    except AIInvalidOutputError as error:
        raise OutputValidationFailure([error.detail or "invalid JSON"]) from None

    # Undo the provider-schema "optional became nullable" mapping only; the
    # original model then validates exactly as defined.
    data = strip_optional_nulls(output_model, data)

    try:
        return output_model.model_validate(data)
    except ValidationError as error:
        problems = [
            f"{'.'.join(str(part) for part in item['loc']) or '(root)'}: {item['msg']}"
            for item in error.errors(include_input=False, include_url=False)
        ]
        raise OutputValidationFailure(problems) from None


def repair_instruction(errors: list[str]) -> str:
    listed = "\n".join(f"- {problem}" for problem in errors[:20])
    return (
        "Your previous response did not match the required JSON schema:\n"
        f"{listed}\n"
        "Respond again with only the corrected JSON object. Do not add any other text."
    )
