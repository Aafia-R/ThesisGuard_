"""
CP9 HUMAN grading: does each sampled item's evidence SUPPORT its statement?

The system never judges semantic support (README section 7B), so this is
the only measure of it. It is separate from the automatic quote/gold
overlap in metrics.py: an item can quote exactly the right sentence and
still misstate what it says.

Selection is fixed IN ADVANCE (plan.SAMPLING) and does not look at what a
model wrote: within each (model, thesis, aspect) cell of the FIRST repeat,
items are ranked by a keyed hash of their identity (model, thesis, aspect,
position) and the first `per_cell` are taken; if a model has more than
`max_per_model`, the lowest hashes overall are kept.

Blinding: the grading sheet shows a random-looking ID, the thesis, the
aspect, the statement, its status and reasoning, and each quote with the
FULL page text it comes from. It never shows which model produced the item;
rows are ordered by the blind ID, which mixes models. The key (ID -> model)
is a separate file the grader should not open until grading is done.
"""

import csv
import hashlib
import io
import json

SUPPORT_GRADES = ("supported", "partially_supported", "not_supported", "misrepresents")
UNSUPPORTED = ("not_supported", "misrepresents")

RUBRIC = """\
Grade each row on its own, using only the quoted page text shown in the row.

support (choose one):
  supported            The quotes, read in context, say what the statement says.
  partially_supported  The quotes support part of the statement; part is added or overstated.
  not_supported        The quotes do not say this (wrong place, or unrelated).
  misrepresents        The quotes say something different or opposite.
status_appropriate (yes/no):
  'stated' must be explicit in the thesis; 'inferred' must be a reasonable inference
  that is marked as such; 'contradictory' must cite two quotes that really conflict.
aspect_relevant (yes/no):
  The item is about the aspect named in the row (e.g. a methodology item under methodology).

Unsupported rate (threshold in backend/evaluation/plan.py) =
  (not_supported + misrepresents) / graded rows, per model.
"""


def _key(seed: str, model: str, thesis: str, aspect: str, position: int) -> str:
    return hashlib.sha256(f"{seed}|{model}|{thesis}|{aspect}|{position}".encode()).hexdigest()


def sample(records: list[dict], *, seed: str, per_cell: int, max_per_model: int) -> list[dict]:
    """Deterministic selection (see module docstring). Returns rows with blind IDs."""
    chosen = []
    by_model: dict[str, list] = {}
    for record in records:
        if record["repeat"] != 0 or record["outcome"] != "succeeded":
            continue
        cell = sorted(((_key(seed, record["model"], record["thesis"], record["aspect"], position), position, item)
                       for position, item in enumerate(record["items"])), key=lambda entry: entry[0])
        for key, position, item in cell[:per_cell]:
            by_model.setdefault(record["model"], []).append((key, record, position, item))
    for entries in by_model.values():
        entries.sort(key=lambda entry: entry[0])
        for key, record, position, item in entries[:max_per_model]:
            chosen.append({"blind_id": key[:12], "model": record["model"], "thesis": record["thesis"],
                           "aspect": record["aspect"], "position": position, "item": item})
    chosen.sort(key=lambda row: row["blind_id"])
    return chosen


def grading_sheet(rows: list[dict], page_texts: dict[str, dict[int, str]]) -> str:
    """CSV for the grader: no model column; empty grade columns."""
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["blind_id", "thesis", "aspect", "status", "statement", "reasoning", "quotes_with_page_text",
                     "support", "status_appropriate", "aspect_relevant", "note"])
    for row in rows:
        item = row["item"]
        quotes = "\n\n".join(
            f"[page {ev['page']}] QUOTE: {ev.get('quote')}\nPAGE TEXT: {page_texts[row['thesis']].get(ev['page'], '')}"
            for ev in item["evidence"])
        writer.writerow([row["blind_id"], row["thesis"], row["aspect"], item["status"], item["statement"],
                         item.get("reasoning") or "", quotes, "", "", "", ""])
    return out.getvalue()


def grading_key(rows: list[dict]) -> str:
    return json.dumps({row["blind_id"]: {"model": row["model"], "thesis": row["thesis"], "aspect": row["aspect"],
                                         "position": row["position"]} for row in rows}, indent=2, sort_keys=True)


class GradingError(ValueError):
    pass


def unsupported_rates(grades_csv: str, key_json: str) -> dict[str, float]:
    """Per model: (not_supported + misrepresents) / graded rows. Every row must be graded."""
    key = json.loads(key_json)
    counts: dict[str, list[int]] = {}
    for row in csv.DictReader(io.StringIO(grades_csv)):
        grade = (row.get("support") or "").strip()
        if grade not in SUPPORT_GRADES:
            raise GradingError(f"row {row.get('blind_id')}: support must be one of {SUPPORT_GRADES}")
        model = key[row["blind_id"]]["model"]
        graded, unsupported = counts.setdefault(model, [0, 0])
        counts[model] = [graded + 1, unsupported + (grade in UNSUPPORTED)]
    return {model: unsupported / graded for model, (graded, unsupported) in counts.items()}
