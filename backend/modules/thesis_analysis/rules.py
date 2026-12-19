"""
Status rules, enforced in code AFTER mechanical grounding (deterministic).

Grounding (backend/ai/grounding.py) has already dropped every item with a
quote that could not be located in the supplied excerpts, and recorded each
located quote's exact page offsets. These rules then decide what an item's
status may be. They can only keep, downgrade or drop an item; they never
upgrade one.

  stated         >= 1 located quote
  inferred       >= 1 located quote AND reasoning
  uncertain      >= 1 located quote AND reasoning
  contradictory  >= 2 DISTINCT located quotes AND reasoning
  missing        NO quote; and only if every target chunk of the aspect was
                 supplied (coverage.complete_for_targets). Otherwise the
                 model could not have known, so the item becomes
                 'not_assessed'.

Model confidence is kept only as the model's own label (low/medium/high);
it is never presented as a probability.
"""

from collections import Counter
from dataclasses import dataclass, field

from backend.modules.evidence.spans import SpanError, match_kind, quote_sha256
from backend.modules.thesis_analysis.aspects import NOT_ASSESSED, REASONING_REQUIRED


@dataclass
class EvidenceResult:
    page_number: int
    start_offset: int
    end_offset: int
    quote_sha256: str
    match: str
    role: str


@dataclass
class ItemResult:
    kind: str
    statement: str
    status: str
    reasoning: str | None
    model_confidence: str | None
    evidence: list[EvidenceResult] = field(default_factory=list)


def apply_rules(items, texts: dict[int, str], coverage: dict) -> tuple[list[ItemResult], Counter]:
    kept, dropped = [], Counter()
    for item in items:
        if not item.statement.strip():
            dropped["empty_statement"] += 1
            continue
        reasoning = (item.reasoning or "").strip() or None
        spans, evidence = set(), []
        role = "contradiction" if item.status == "contradictory" else "support"
        problem = None
        for quote in item.evidence:
            if quote.start_offset is None or quote.end_offset is None:
                problem = "quote_not_located"
                break
            key = (quote.page_number, quote.start_offset, quote.end_offset)
            if key in spans:
                continue
            located = texts.get(quote.page_number, "")[quote.start_offset:quote.end_offset]
            try:
                match = match_kind(quote.quote, located)
            except SpanError:
                problem = "quote_does_not_match_span"
                break
            spans.add(key)
            evidence.append(EvidenceResult(*key, quote_sha256(located), match, role))
        if problem:
            dropped[problem] += 1
            continue

        status = item.status
        if status == "missing":
            if evidence:
                dropped["missing_with_evidence"] += 1
                continue
            if not coverage.get("complete_for_targets"):
                status = NOT_ASSESSED
        elif not evidence:
            dropped[f"{status}_without_evidence"] += 1
            continue
        elif status in REASONING_REQUIRED and reasoning is None:
            dropped[f"{status}_without_reasoning"] += 1
            continue
        elif status == "contradictory" and len(evidence) < 2:
            dropped["contradictory_needs_two_quotes"] += 1
            continue

        kept.append(ItemResult(item.kind, item.statement.strip(), status, reasoning,
                               item.model_confidence, evidence))
    return kept, dropped
