"""
Stored candidates -> CSP -> ranked selection. Used when a set completes and
when the owner asks for a reselection (no AI call). Validity is ALWAYS
recomputed here against the current thesis text and literature, so an
invalid candidate can never be selected (CSP hard constraint H4).
"""

from dataclasses import dataclass, replace

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.modules.documents.models import DocumentPage, ThesisDocument
from backend.modules.literature.models import LiteratureWork
from backend.modules.viva_questions import repository, validity
from backend.modules.viva_questions.categories import ASPECT_QUESTIONS
from backend.modules.viva_questions.csp import NODE_BUDGET, CSPConfig, Candidate, solve
from backend.modules.viva_questions.models import QuestionSet


@dataclass
class Choice:
    ranked_ids: list[int]
    relaxed: list[str]
    notices: list[str]
    objective: dict


def config_from(stored: dict) -> CSPConfig:
    return CSPConfig(max_total=stored["max_total"], max_per_aspect=stored["max_per_aspect"],
                     max_candidates_per_aspect=stored["max_candidates_per_aspect"],
                     duplicate_jaccard=stored["duplicate_jaccard"],
                     relaxation_order=tuple(stored["relaxation_order"]),
                     node_budget=stored.get("node_budget", NODE_BUDGET))     # v1 configs had no budget


def page_texts(db: Session, document_id: int) -> dict[int, str]:
    return {page.page_number: page.text
            for page in db.scalars(select(DocumentPage).where(DocumentPage.document_id == document_id))}


def works_by_id(db: Session, document_id: int) -> dict:
    return {work.id: work for work in db.scalars(select(LiteratureWork).where(LiteratureWork.document_id == document_id))}


def choose(db: Session, question_set: QuestionSet, document: ThesisDocument,
           node_budget: int | None = None) -> Choice:
    """`node_budget` overrides the stored budget (the owner's interactive reselection uses a smaller one)."""
    loaded = repository.load_candidates(db, question_set.id)
    texts, works = page_texts(db, document.id), works_by_id(db, document.id)
    current = question_set.content_fingerprint == document.content_fingerprint
    candidates, ids, invalid = [], {}, 0
    for entry in loaded:
        c = entry.candidate
        found = validity.problems(entry.evidence, entry.references, texts, works, current)
        invalid += bool(found)
        first = entry.evidence[0] if entry.evidence else None
        key = f"{c.aspect}:{c.position:02d}"
        ids[key] = c.id
        candidates.append(Candidate(
            key=key, aspect=c.aspect, category=c.category, difficulty=c.difficulty, examiner=c.examiner,
            text=c.text, primary_span=(first.page_number, first.start_offset, first.end_offset) if first else None,
            thesis_quotes=len(entry.evidence), verified_literature=bool(entry.references), valid=not found))
    config = config_from(question_set.csp_config)
    if node_budget is not None:
        config = replace(config, node_budget=node_budget)
    result = solve(candidates, config, aspect_order=tuple(ASPECT_QUESTIONS))
    notices = list(result.notices)
    if invalid:
        notices.append(f"{invalid} candidate question(s) excluded: evidence changed or a cited work is no longer "
                       "usable.")
    for aspect in question_set.aspects:
        entry = question_set.coverage.get(aspect, {})
        if entry.get("error"):
            notices.append(f"Aspect '{aspect}': no candidates (generation failed: {entry['error']}).")
        elif entry.get("skipped"):
            notices.append(f"Aspect '{aspect}': no candidates ({entry['skipped']}).")
        elif entry.get("candidates_kept") == 0:
            notices.append(f"Aspect '{aspect}': the model returned no usable candidate.")
    objective = {**result.objective, "candidates": len(candidates), "invalid": invalid}
    return Choice([ids[key] for key in result.keys], result.relaxed, notices, objective)
