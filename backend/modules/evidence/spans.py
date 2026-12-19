"""
Evidence spans: the deterministic, AI-free core of evidence handling.

An evidence span is (document_id, page_number, start, end): zero-based Python
string indexes into the exact canonical text of ONE page (DocumentPage.text),
end exclusive. It is only meaningful together with the document's content
fingerprint: if the canonical text changes, every span becomes stale.

ThesisGuard keeps three questions strictly apart:

  1. RETRIEVAL RELEVANCE   "is this text likely related to the query?"
                           (BM25 rank/score; backend/modules/retrieval). Proves
                           nothing about any claim.
  2. MECHANICAL VALIDATION "does this exact text exist at these offsets in the
                           current thesis text?" (this module and
                           backend/ai/grounding.py). Deterministic.
  3. SEMANTIC SUPPORT      "does the quoted text actually support the claim?"
                           Not evaluated anywhere in ThesisGuard yet; always
                           recorded as SEMANTIC_NOT_EVALUATED.
"""

import hashlib
import re
from dataclasses import dataclass

SEMANTIC_NOT_EVALUATED = "not_evaluated"
_SPACE = re.compile(r"\s+")


class SpanError(ValueError):
    """A span is invalid or stale. `reason` is a short machine-readable code."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class EvidenceSpan:
    document_id: int
    page_number: int
    start: int
    end: int

    def __post_init__(self):
        if self.page_number < 1 or self.start < 0 or self.end <= self.start:
            raise SpanError("malformed_span")


def slice_span(span: EvidenceSpan, texts: dict[int, str]) -> str:
    """The exact text of a span. `texts`: page_number -> canonical text."""
    text = texts.get(span.page_number)
    if text is None:
        raise SpanError("page_missing")
    if span.end > len(text):
        raise SpanError("offsets_out_of_range")
    return text[span.start:span.end]


def validate_span(span: EvidenceSpan, texts: dict[int, str], *, recorded_fingerprint: str | None,
                  current_fingerprint: str | None) -> str:
    """
    Mechanical validation: the span belongs to the CURRENT text and its
    offsets are valid. Returns the exact text. Says nothing about meaning.
    """
    if not recorded_fingerprint or recorded_fingerprint != current_fingerprint:
        raise SpanError("stale_content")
    return slice_span(span, texts)


def quote_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def match_kind(quote: str, located_text: str) -> str:
    """'exact' if identical; 'whitespace' if equal only after collapsing whitespace."""
    if quote == located_text:
        return "exact"
    if _SPACE.sub(" ", quote).strip() == _SPACE.sub(" ", located_text).strip():
        return "whitespace"
    raise SpanError("quote_does_not_match_span")
