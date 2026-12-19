"""
Mechanical grounding of AI output against the context supplied to the task.

What this PROVES (deterministically):
  * every thesis quote appears verbatim (whitespace-insensitive) on a page
    that was supplied to this call, at the recorded offsets into that page's
    canonical text (zero-based Python string indexes, end exclusive);
  * every external reference names a work supplied to this call, with a
    basis the work actually has (V1: never full text);
  * free-text reasoning contains no URLs, DOIs or author-year citations.

What it CANNOT prove (model behaviour, never claimed):
  * that a located quote actually SUPPORTS the question, claim or judgement
    built on it, or that it was understood in context;
  * that an abstract supports a claim (only that a quoted phrase is in it);
  * that nothing important was omitted.
Hence every report carries semantic_support = "not_evaluated", and output is
described as "quote located in the thesis", never as "verified".
"""

import re
from collections import Counter
from dataclasses import dataclass, field

from pydantic import BaseModel

from backend.ai.errors import AIGroundingFailedError
from backend.ai.evidence import ExternalEvidence, ThesisEvidence
from backend.ai.prompts import CollectedInput
from backend.ai.tasks import GuardrailPolicy

_CITATION_PATTERNS = (
    re.compile(r"https?://|www\.", re.IGNORECASE),
    re.compile(r"\b10\.\d{4,9}/\S+"),                                         # DOI
    re.compile(r"\([A-Z][\w'\-]+(?: et al\.?| and [A-Z][\w'\-]+)?,? (?:19|20)\d{2}[a-z]?\)"),
    re.compile(r"\b[A-Z][\w'\-]+(?: et al\.?| and [A-Z][\w'\-]+)? \((?:19|20)\d{2}[a-z]?\)"),
)


@dataclass(frozen=True)
class LocatedQuote:
    document_id: int
    page_number: int
    start_offset: int
    end_offset: int


@dataclass
class GroundingReport:
    quotes_located: int = 0
    items_kept: int = 0
    items_dropped: int = 0
    failures: Counter = field(default_factory=Counter)        # reason codes only
    located: list[LocatedQuote] = field(default_factory=list)
    semantic_support: str = "not_evaluated"


def _normalise_with_map(text: str) -> tuple[str, list[int]]:
    chars, mapping, previous_space = [], [], True
    for index, char in enumerate(text):
        if char.isspace():
            if not previous_space:
                chars.append(" ")
                mapping.append(index)
            previous_space = True
        else:
            chars.append(char)
            mapping.append(index)
            previous_space = False
    while chars and chars[-1] == " ":
        chars.pop()
        mapping.pop()
    return "".join(chars), mapping


def locate(quote: str, page_text: str) -> tuple[int, int] | None:
    """Offsets of `quote` in `page_text`: exact first, then whitespace-insensitive."""
    position = page_text.find(quote)
    if position >= 0:
        return position, position + len(quote)

    normalised_page, mapping = _normalise_with_map(page_text)
    normalised_quote, _ = _normalise_with_map(quote)
    if not normalised_quote:
        return None
    position = normalised_page.find(normalised_quote)
    if position < 0:
        return None
    return mapping[position], mapping[position + len(normalised_quote) - 1] + 1


def _contains_citation(text: str) -> bool:
    return any(pattern.search(text) for pattern in _CITATION_PATTERNS)


def _evidence_objects(value):
    if isinstance(value, (ThesisEvidence, ExternalEvidence)):
        yield value
    elif isinstance(value, BaseModel):
        for name in type(value).model_fields:
            yield from _evidence_objects(getattr(value, name))
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _evidence_objects(item)


def _free_text(value):
    """Every string in the output except inside evidence objects."""
    if isinstance(value, (ThesisEvidence, ExternalEvidence)):
        return
    if isinstance(value, str):
        yield value
    elif isinstance(value, BaseModel):
        for name in type(value).model_fields:
            yield from _free_text(getattr(value, name))
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _free_text(item)


class _Grounder:
    def __init__(self, collected: CollectedInput, policy: GuardrailPolicy, report: GroundingReport):
        self.policy = policy
        self.report = report
        label_to_document = {label: doc_id for doc_id, label in collected.document_labels.items()}
        # Several excerpts of the same page may be supplied.
        self.pages: dict[tuple[str, int], list] = {}
        for page in collected.pages:
            key = (collected.document_labels[page.document_id], page.page_number)
            self.pages.setdefault(key, []).append(page)
        self.label_to_document = label_to_document
        self.works = {collected.work_labels[work.work_id]: work for work in collected.works}

    def thesis_failure(self, evidence: ThesisEvidence) -> str | None:
        candidates = self.pages.get((evidence.source, evidence.page_number))
        if not candidates:
            return "page_not_supplied"

        quote = evidence.quote
        if len(quote.strip()) < self.policy.min_quote_chars or len(quote.split()) < self.policy.min_quote_words:
            return "quote_too_short"

        # Offsets are always offsets into the FULL canonical page text. For an
        # excerpt starting at `base`, the excerpt covers [base, base + len).
        if evidence.start_offset is not None or evidence.end_offset is not None:
            start, end = evidence.start_offset, evidence.end_offset
            page = next((
                candidate for candidate in candidates
                if start is not None and end is not None
                and candidate.start_offset <= start < end <= candidate.start_offset + len(candidate.content.text)
                and candidate.content.text[start - candidate.start_offset:end - candidate.start_offset] == quote
            ), None)
            if page is None:
                return "offsets_do_not_match_quote"
        else:
            page = None
            for candidate in candidates:
                found = locate(quote, candidate.content.text)
                if found is not None:
                    page = candidate
                    start, end = found[0] + candidate.start_offset, found[1] + candidate.start_offset
                    break
            if page is None:
                return "quote_not_found_on_page"

        evidence.start_offset, evidence.end_offset = start, end
        self.pending.append(LocatedQuote(page.document_id, page.page_number, start, end))
        return None

    def external_failure(self, evidence: ExternalEvidence) -> str | None:
        if not self.policy.allow_external_evidence:
            return "external_evidence_not_allowed"
        work = self.works.get(evidence.work)
        if work is None:
            return "work_not_supplied"
        if evidence.basis == "full_text":
            return "full_text_not_available_in_v1"
        if evidence.basis not in work.available_bases:
            return "basis_not_available_for_work"
        if evidence.quote is not None:
            if evidence.basis != "abstract" or work.abstract is None:
                return "quote_requires_abstract_basis"
            if locate(evidence.quote, work.abstract.text) is None:
                return "quote_not_found_in_abstract"
        return None

    def item_failures(self, item) -> list[str]:
        self.pending: list[LocatedQuote] = []
        failures, thesis_quotes = [], 0

        for evidence in _evidence_objects(item):
            if isinstance(evidence, ThesisEvidence):
                problem = self.thesis_failure(evidence)
                if problem is None:
                    thesis_quotes += 1
            else:
                problem = self.external_failure(evidence)
            if problem:
                failures.append(problem)

        if self.policy.require_thesis_evidence and thesis_quotes == 0 and "no_thesis_evidence" not in failures:
            failures.append("no_thesis_evidence")

        if self.policy.reject_citations_in_free_text and any(_contains_citation(t) for t in _free_text(item)):
            failures.append("citation_in_free_text")

        return failures


def ground_output(output: BaseModel, collected: CollectedInput,
                  policy: GuardrailPolicy) -> GroundingReport:
    """
    Check (and annotate with computed offsets) every evidence item. Items are
    the elements of the output's top-level list fields; an output without
    list fields is a single item. Failing items are dropped or the whole
    output is rejected, according to the task's policy.
    """
    report = GroundingReport()
    grounder = _Grounder(collected, policy, report)

    list_fields = [
        name for name in type(output).model_fields
        if isinstance(getattr(output, name), list)
        and all(isinstance(element, BaseModel) for element in getattr(output, name))
    ]

    def judge(item) -> bool:
        failures = grounder.item_failures(item)
        if failures:
            report.failures.update(failures)
            if policy.on_ungrounded == "reject":
                raise AIGroundingFailedError("ungrounded output: " + ",".join(sorted(set(failures))))
            report.items_dropped += 1
            return False
        report.located.extend(grounder.pending)
        report.quotes_located += len(grounder.pending)
        report.items_kept += 1
        return True

    if list_fields:
        for name in list_fields:
            setattr(output, name, [element for element in getattr(output, name) if judge(element)])
    else:
        if not judge(output):
            raise AIGroundingFailedError("ungrounded output: " + ",".join(sorted(report.failures)))

    if report.items_kept < policy.min_grounded_items:
        # The reason codes are fixed internal strings (never quotes or output
        # text), so they may travel in the diagnostic detail.
        dropped = f"; dropped: {','.join(sorted(report.failures))}" if report.failures else ""
        raise AIGroundingFailedError(
            f"only {report.items_kept} grounded item(s); {policy.min_grounded_items} required{dropped}"
        )
    return report
