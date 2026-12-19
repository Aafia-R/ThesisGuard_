"""
Context assembly for one aspect (deterministic, no AI).

  1. Eligible chunks: body, abstract and appendix (front matter and
     references are never sent for analysis).
  2. TARGET chunks: those whose (inherited) section type is one of the
     aspect's target types, e.g. 'methodology'.
  3. Rank targets by BM25 for the aspect's fixed query and add them, best
     first, while they fit the character budget. Then, if room remains, add
     the best-scoring NON-target chunks (the fallback; for aspects without
     target types, e.g. technical design, this is the only source).
  4. Turn the selected chunks into page excerpts (adjacent excerpts on the
     same page are merged when only whitespace separates them), in reading
     order.

The coverage report records exactly what was and was not supplied; it is
what makes "missing" honest: a model may only call something missing if
EVERY target chunk was supplied (complete_for_targets).

Budget: ThesisGuard reserves ~3 characters per token (conservative), so
    tokens = 0.9 * context window - max output - prompt overhead
             (and never more than the model's per-minute token budget, if known)
    characters = 3 * tokens
"""

from dataclasses import dataclass

from backend.ai.evidence import SuppliedPage
from backend.modules.retrieval.service import DocumentIndex
from backend.modules.thesis_analysis.aspects import Aspect

ELIGIBLE_KINDS = ("body", "abstract", "appendix")
PROMPT_OVERHEAD_TOKENS = 1200
CHARS_PER_TOKEN = 3


def budget_chars(model, max_output_tokens: int) -> int:
    tokens = int(model.context_window_tokens * 0.9) - max_output_tokens - PROMPT_OVERHEAD_TOKENS
    tpm = model.rate_limits.tpm
    if isinstance(tpm, int) and not isinstance(tpm, bool):
        tokens = min(tokens, tpm - max_output_tokens - PROMPT_OVERHEAD_TOKENS)
    return max(0, tokens) * CHARS_PER_TOKEN


@dataclass
class AssembledContext:
    excerpts: list[SuppliedPage]
    coverage: dict
    chunk_indexes: list[int]


def assemble(index: DocumentIndex, aspect: Aspect, budget: int) -> AssembledContext:
    from backend.modules.retrieval.service import ranked

    eligible = [chunk for chunk in index.chunks if chunk.kind in ELIGIBLE_KINDS]
    targets = [chunk for chunk in eligible if chunk.section_type in aspect.target_section_types]
    scores = {chunk.chunk_index: score for chunk, score in ranked(index, aspect.query, ELIGIBLE_KINDS)}

    def by_relevance(chunks):
        return sorted(chunks, key=lambda c: (-scores.get(c.chunk_index, 0.0), c.chunk_index))

    selected, used = [], 0

    def try_add(chunk) -> bool:
        nonlocal used
        size = len(chunk.text)
        if used + size > budget:
            return False
        selected.append(chunk)
        used += size
        return True

    targets_selected = sum(1 for chunk in by_relevance(targets) if try_add(chunk))
    target_ids = {chunk.chunk_index for chunk in targets}
    fallback = [c for c in eligible if c.chunk_index not in target_ids and scores.get(c.chunk_index, 0) > 0]
    fallback_selected = sum(1 for chunk in by_relevance(fallback) if try_add(chunk))

    selected.sort(key=lambda chunk: chunk.chunk_index)
    excerpts = _excerpts(index, selected)
    coverage = {
        "target_section_types": list(aspect.target_section_types),
        "target_types_present": bool(targets),
        "target_chunks": len(targets),
        "target_chunks_supplied": targets_selected,
        "complete_for_targets": bool(targets) and targets_selected == len(targets),
        "fallback_chunks_supplied": fallback_selected,
        "eligible_chunks": len(eligible),
        "chars_supplied": used,
        "budget_chars": budget,
        "excerpts": len(excerpts),
    }
    return AssembledContext(excerpts, coverage, [chunk.chunk_index for chunk in selected])


def _excerpts(index: DocumentIndex, chunks) -> list[SuppliedPage]:
    spans: list[list[int]] = []                     # [page, start, end]
    for chunk in chunks:
        for page, start, end in chunk.segments:
            if spans and spans[-1][0] == page and not index.texts[page][spans[-1][2]:start].strip():
                spans[-1][2] = max(spans[-1][2], end)
            else:
                spans.append([page, start, end])
    spans.sort()
    return [SuppliedPage.excerpt(index.document_id, page, index.texts[page], start, end)
            for page, start, end in spans]
