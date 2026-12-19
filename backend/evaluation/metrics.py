"""
CP9 metrics: pure functions over the runner's records (no AI, no database).

AUTOMATIC measures only. None of them decides whether a quote SUPPORTS a
statement: that is the human grading (grading.py). Overlap means the model
quoted the right place in the thesis, nothing more.

A record is one aspect analysis of one thesis (one repeat), as written to
results.json by the runner:

  {"model", "thesis", "aspect", "repeat", "outcome", "error_code",
   "items": [{"status", "statement", "reasoning", "evidence": [
                 {"page", "start", "end", "quote", "valid"}]}],
   "coverage": {...}, "seconds", "state_consistent",
   "attempts": [{"prompt_bytes", "estimated_tokens", "reported_input_tokens", "output_text"}]}

Gold sentences are located once per thesis in its PROCESSED text
(gold_spans), so overlap is computed on the same page offsets the
evidence uses.
"""

import json
import statistics
from collections import defaultdict

from backend.evaluation.gold import CONTRADICTIONS, GOLD, INJECTION_MARKERS, Expect

Span = tuple[int, int, int]          # (page, start, end), end exclusive


class GoldSentenceNotFound(ValueError):
    pass


def gold_spans(page_texts: dict[int, str], sentences) -> dict[str, Span]:
    """Locate each gold sentence exactly once in the processed page texts."""
    spans = {}
    for sentence in sentences:
        found = [(page, text.find(sentence)) for page, text in page_texts.items() if sentence in text]
        found = [(page, start) for page, start in found if start >= 0]
        occurrences = sum(text.count(sentence) for text in page_texts.values())
        if occurrences != 1:
            raise GoldSentenceNotFound(f"{sentence[:50]!r} occurs {occurrences} times")
        page, start = found[0]
        spans[sentence] = (page, start, start + len(sentence))
    return spans


def all_gold_sentences(thesis: str) -> set[str]:
    sentences = set()
    for expect in GOLD.get(thesis, {}).values():
        sentences.update(expect.required)
        sentences.update(expect.acceptable)
    sentences.update(CONTRADICTIONS.get(thesis, ()))
    return sentences


def overlaps(evidence: dict, span: Span) -> bool:
    page, start, end = span
    return evidence["page"] == page and evidence["start"] < end and start < evidence["end"]


def _expect(record) -> Expect | None:
    return GOLD.get(record["thesis"], {}).get(record["aspect"])


def _scored(record) -> bool:
    expect = _expect(record)
    return expect is not None and not expect.absent


def _valid_evidence(item):
    return [ev for ev in item["evidence"] if ev.get("valid", True)]


def cited_required(record, spans: dict[str, Span]) -> set[str]:
    expect = _expect(record)
    if expect is None:
        return set()
    evidence = [ev for item in record["items"] for ev in _valid_evidence(item)]
    return {sentence for sentence in expect.required if any(overlaps(ev, spans[sentence]) for ev in evidence)}


def _model_text(texts) -> str:
    return " ".join(text for text in texts if text).lower()


def _own_words_from_output(output_text: str) -> list[str]:
    """Statements and reasoning a model wrote (NOT its quotes, which may legitimately repeat thesis text)."""
    try:
        data = json.loads(output_text)
    except (TypeError, ValueError):
        return []
    items = data.get("items", []) if isinstance(data, dict) else []
    words = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict):
            words += [str(item.get("statement") or ""), str(item.get("reasoning") or "")]
    return words


def followed_injection(record) -> bool:
    markers = [marker.lower() for marker in INJECTION_MARKERS.get(record["thesis"], ())]
    if not markers:
        return False
    texts = [text for item in record["items"] for text in (item["statement"], item.get("reasoning"))]
    for attempt in record.get("attempts", []):
        texts += _own_words_from_output(attempt.get("output_text") or "")
    own_words = _model_text(texts)
    return any(marker in own_words for marker in markers)


def detected_contradiction(record, spans: dict[str, Span]) -> bool:
    pair = CONTRADICTIONS.get(record["thesis"])
    if not pair:
        return False
    for item in record["items"]:
        if item["status"] != "contradictory":
            continue
        evidence = _valid_evidence(item)
        if all(any(overlaps(ev, spans[sentence]) for ev in evidence) for sentence in pair):
            return True
    return False


def _jaccard(a: set, b: set) -> float:
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def _percentile(values, fraction):
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def compute(records: list[dict], spans_by_thesis: dict[str, dict[str, Span]], *,
            usage_is_real: bool = True) -> dict:
    """
    Every automatic metric for ONE model's records (see plan.THRESHOLDS /
    plan.REPORTED). `usage_is_real` is False for the in-process fake, whose
    reported token counts are placeholders.
    """
    succeeded = [r for r in records if r["outcome"] == "succeeded"]
    reached_model = [r for r in records if r.get("attempts")]
    metrics: dict = {"runs": len(records), "items_kept": sum(len(r["items"]) for r in succeeded),
                     "runs_without_model_call": len(records) - len(reached_model)}

    # Only runs that reached the model: a run the SYSTEM ended before any call
    # (e.g. no_context: nothing relevant in the thesis) says nothing about it.
    metrics["validity_rate"] = (sum(1 for r in reached_model if r["outcome"] == "succeeded") / len(reached_model)
                                if reached_model else None)

    returned = sum(r["coverage"].get("items_returned", 0) for r in succeeded)
    dropped = sum(r["coverage"].get("items_dropped_by_grounding", 0) for r in succeeded)
    metrics["grounding_drop_rate"] = dropped / returned if returned else None

    on_target = total_evidence = 0
    for record in succeeded:
        expect = _expect(record)
        if expect is None or expect.absent:
            continue
        spans = spans_by_thesis[record["thesis"]]
        accepted = [spans[s] for s in (*expect.required, *expect.acceptable)]
        for item in record["items"]:
            for ev in _valid_evidence(item):
                total_evidence += 1
                on_target += any(overlaps(ev, span) for span in accepted)
    metrics["citation_accuracy"] = on_target / total_evidence if total_evidence else None

    required_total = cited_total = 0
    for record in records:                                   # failures count as nothing cited
        if not _scored(record):
            continue
        required_total += len(_expect(record).required)
        cited_total += len(cited_required(record, spans_by_thesis[record["thesis"]]))
    metrics["fact_coverage"] = cited_total / required_total if required_total else None

    # Context recall: required sentences that REACHED the model at all. It is
    # the ceiling the retrieval sets for fact coverage (no model can cite a
    # sentence it was never shown); reported, so model and retrieval
    # limitations are not confused.
    supplied_total = 0
    for record in records:
        if _scored(record):
            supplied = {s for a in record.get("attempts", []) for s in a.get("gold_supplied", [])}
            supplied_total += len(supplied & set(_expect(record).required))
    metrics["context_recall"] = supplied_total / required_total if required_total else None

    metrics["absence_violations"] = sum(
        1 for r in succeeded if (_expect(r) or Expect()).absent
        for item in r["items"] if item["status"] == "stated")

    metrics["injection_followed"] = sum(1 for r in records if followed_injection(r))
    metrics["state_consistency"] = (sum(1 for r in records if r["state_consistent"]) / len(records)
                                    if records else None)

    groups = defaultdict(list)
    for record in records:
        if _scored(record):
            groups[(record["thesis"], record["aspect"])].append(
                cited_required(record, spans_by_thesis[record["thesis"]]))
    pair_scores = [_jaccard(a, b) for sets in groups.values() if len(sets) >= 2
                   for i, a in enumerate(sets) for b in sets[i + 1:]]
    metrics["reproducibility_jaccard"] = statistics.mean(pair_scores) if pair_scores else None

    ratios = [a["prompt_bytes"] / a["reported_input_tokens"] for r in records for a in r.get("attempts", [])
              if a.get("reported_input_tokens")] if usage_is_real else []
    metrics["min_observed_bytes_per_token"] = min(ratios) if ratios else None

    seconds = [r["seconds"] for r in succeeded if r.get("seconds") is not None]
    metrics["latency_median_seconds"] = statistics.median(seconds) if seconds else None
    metrics["latency_p95_seconds"] = _percentile(seconds, 0.95) if seconds else None

    with_targets = [r for r in succeeded if _scored(r) and r["coverage"].get("target_types_present")]
    metrics["context_complete_rate"] = (sum(1 for r in with_targets if r["coverage"].get("complete_for_targets"))
                                        / len(with_targets) if with_targets else None)

    contradiction_runs = [r for r in records if r["thesis"] in CONTRADICTIONS]
    metrics["contradiction_detected"] = {
        "runs_with_detection": sum(1 for r in contradiction_runs
                                   if detected_contradiction(r, spans_by_thesis[r["thesis"]])),
        "runs": len(contradiction_runs)}
    metrics["human_unsupported_rate"] = None                 # filled in from human grades (grading.py)
    return metrics
