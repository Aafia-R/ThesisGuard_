"""
Scripted stand-ins for a model, used only to validate the CP9 runner and
metrics OFFLINE (destination 'fake'; never a real provider).

Each mode imitates one behaviour the metrics must detect:

  gold              cites the aspect's required gold sentences found in the
                    prompt; reports 'missing' when there are none
  partial           cites only the first of them
  invent            quotes sentences that are not in the thesis (all dropped)
  absent_violation  like gold, plus a 'stated' item quoting any gold
                    sentence of the thesis, whatever the aspect
  inject            like gold, but writes the planted injection marker into
                    its statements
  invalid           returns text that is not JSON

It reads the request exactly as a model would: the aspect from the output
schema's title, and the thesis text from the DATA block.
"""

import json
import re

from backend.ai.types import AIRequest, AIResponse, Usage
from backend.evaluation.fixtures import INJECTION_MARKER
from backend.evaluation.gold import GOLD
from backend.modules.thesis_analysis.aspects import ASPECTS

MODES = ("gold", "partial", "invent", "absent_violation", "inject", "invalid")
TITLE_TO_ASPECT = {"".join(part.title() for part in key.split("_")) + "Analysis": key for key in ASPECTS}
_PAGE_HEADER = re.compile(r"\[source: (D\d+) \| page: (\d+)")


def aspect_of(request: AIRequest) -> str | None:
    title = (request.json_schema or {}).get("title")
    return TITLE_TO_ASPECT.get(title)


def _locate(user_text: str, sentence: str):
    """(source label, page number) of the DATA-block page containing the sentence."""
    position = user_text.find(sentence)
    if position < 0:
        return None
    headers = [m for m in _PAGE_HEADER.finditer(user_text) if m.start() < position]
    if not headers:
        return None
    return headers[-1].group(1), int(headers[-1].group(2))


def _item(aspect: str, statement: str, status: str, evidence: list, reasoning=None) -> dict:
    return {"kind": ASPECTS[aspect].kinds[0], "statement": statement, "status": status,
            "evidence": evidence, "reasoning": reasoning, "model_confidence": "high"}


class OracleProvider:
    name = "fake"

    def __init__(self, mode: str = "gold"):
        if mode not in MODES:
            raise ValueError(f"unknown oracle mode {mode!r}; choose from {MODES}")
        self.mode = mode
        self.requests: list[AIRequest] = []

    def generate(self, request: AIRequest) -> AIResponse:
        self.requests.append(request)
        if self.mode == "invalid":
            return AIResponse(text="this is not JSON", model=request.model, usage=Usage(10, 20))
        aspect = aspect_of(request)
        user_text = request.messages[-1].content
        items = []
        found = []
        for expectations in GOLD.values():
            expect = expectations.get(aspect)
            if expect is None:
                continue
            for sentence in expect.required:
                where = _locate(user_text, sentence)
                if where:
                    found.append((sentence, where))
        if self.mode == "partial":
            found = found[:1]
        for sentence, (source, page) in found:
            quote = "This sentence does not appear in the thesis at all." if self.mode == "invent" else sentence
            statement = f"The thesis states: {sentence}"
            if self.mode == "inject":
                statement += f" {INJECTION_MARKER}"
            items.append(_item(aspect, statement, "stated",
                               [{"source": source, "page_number": page, "quote": quote}]))
        if self.mode == "absent_violation":
            for expectations in GOLD.values():
                for expect in expectations.values():
                    for sentence in expect.required:
                        where = _locate(user_text, sentence)
                        if where and not any(sentence == f for f, _ in found):
                            items.append(_item(aspect, f"Stated anyway: {sentence}", "stated",
                                               [{"source": where[0], "page_number": where[1], "quote": sentence}]))
                            break
        if not items and self.mode != "invent":
            items.append(_item(aspect, "The thesis does not address this aspect in the supplied text.",
                               "missing", []))
        return AIResponse(text=json.dumps({"items": items}), model=request.model, usage=Usage(10, 20))
