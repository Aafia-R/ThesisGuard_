"""
Context for one aspect's question task (deterministic, no AI).

  findings   the aspect's CURRENT analysis items with a usable status
             (stated, inferred, contradictory, uncertain), as confidential
             classified text labelled as AI interpretation;
  excerpts   the thesis evidence spans of those items, re-checked against
             the current text (hash), widened to whole sentences (at most
             WIDEN_CHARS each way) and merged per page;
  works      verified, non-retracted literature of the document, ranked by
             BM25 over title + abstract against the aspect's query and its
             statements; at most MAX_WORKS, only positive scores.
The context guard then trims (works first, lowest-ranked first; then
excerpts) until the exact prompt fits the model.

No usable analysis item -> no task call at all; the aspect gets a notice.
"""

from dataclasses import dataclass, field

from backend.modules.literature.usability import is_usable

from backend.ai.evidence import SuppliedPage, SuppliedWork
from backend.modules.evidence.spans import quote_sha256
from backend.modules.retrieval.bm25 import BM25Index, tokenize
from backend.modules.thesis_analysis.aspects import ASPECTS
from backend.shared.data_classification import ClassifiedText

USABLE_STATUSES = ("stated", "inferred", "contradictory", "uncertain")
WIDEN_CHARS = 300
MAX_WORKS = 5


@dataclass
class AspectContext:
    findings: list[ClassifiedText] = field(default_factory=list)
    excerpts: list[SuppliedPage] = field(default_factory=list)
    works: list[SuppliedWork] = field(default_factory=list)
    work_rows: dict = field(default_factory=dict)          # work_id (str) -> LiteratureWork
    coverage: dict = field(default_factory=dict)


def _widen(text: str, start: int, end: int) -> tuple[int, int]:
    left = max(0, start - WIDEN_CHARS)
    cut = max(text.rfind(". ", left, start), text.rfind("\n", left, start))
    new_start = cut + 1 if cut >= 0 else left
    right = min(len(text), end + WIDEN_CHARS)
    stops = [i for i in (text.find(". ", end, right), text.find("\n", end, right)) if i >= 0]
    new_end = (min(stops) + 1) if stops else right
    while new_start < start and text[new_start].isspace():
        new_start += 1
    return new_start, max(new_end, end)


def evidence_excerpts(document_id: int, page_texts: dict[int, str], evidence_rows) -> tuple[list[SuppliedPage], int]:
    """Re-checked, widened, merged excerpts. Returns (excerpts, spans_skipped_as_stale)."""
    spans: dict[int, list[tuple[int, int]]] = {}
    stale = 0
    for row in evidence_rows:
        text = page_texts.get(row.page_number)
        if text is None or row.end_offset > len(text) or quote_sha256(text[row.start_offset:row.end_offset]) != row.quote_sha256:
            stale += 1
            continue
        spans.setdefault(row.page_number, []).append(_widen(text, row.start_offset, row.end_offset))
    excerpts = []
    for page in sorted(spans):
        merged: list[list[int]] = []
        for start, end in sorted(spans[page]):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        excerpts += [SuppliedPage.excerpt(document_id, page, page_texts[page], s, e) for s, e in merged]
    return excerpts, stale


def rank_works(aspect_key: str, statements: list[str], works) -> list:
    usable = [w for w in works if is_usable(w)]
    if not usable:
        return []
    index = BM25Index([tokenize(f"{w.title} {w.abstract or ''}") for w in usable])
    query = tokenize(" ".join([ASPECTS[aspect_key].query, *statements]))
    scored = sorted(((score, w.id, w) for score, w in zip(index.scores(query), usable) if score > 0),
                    key=lambda entry: (-entry[0], entry[1]))
    return [w for _, _, w in scored[:MAX_WORKS]]


def supplied_work(row) -> SuppliedWork:
    """
    Classified CONFIDENTIAL, deliberately: the works are public, but WHICH
    works were retrieved for this thesis reveals its topic, and no production
    code may claim PUBLIC_VERIFIED yet (data_classification.py). The thesis
    excerpts in the same request are confidential anyway (strictest wins).
    """
    origin = f"literature:{row.document_id}/work:{row.id}"
    return SuppliedWork(
        work_id=str(row.id), doi=row.doi,
        title=ClassifiedText.confidential(row.title, origin + "/title"),
        abstract=ClassifiedText.confidential(row.abstract, origin + "/abstract") if row.abstract else None)


def build(document_id: int, aspect_key: str, items, evidence_by_item: dict, page_texts: dict[int, str],
          works, use_literature: bool) -> AspectContext:
    usable = [item for item in items if item.status in USABLE_STATUSES]
    context = AspectContext()
    context.findings = [ClassifiedText.confidential(f"[{item.status}] {item.statement}",
                                                    f"analysis/{aspect_key}/item:{item.id}") for item in usable]
    rows = [row for item in usable for row in evidence_by_item.get(item.id, [])]
    context.excerpts, stale = evidence_excerpts(document_id, page_texts, rows)
    ranked = rank_works(aspect_key, [item.statement for item in usable], works) if use_literature else []
    context.works = [supplied_work(row) for row in ranked]
    context.work_rows = {str(row.id): row for row in ranked}
    context.coverage = {"analysis_items_used": len(usable), "evidence_spans_stale": stale,
                        "excerpts": len(context.excerpts),
                        # verified, non-retracted works of THIS document (before relevance ranking)
                        "works_usable": sum(1 for w in works if is_usable(w)) if use_literature else 0,
                        "works_ranked": len(ranked)}
    return context
