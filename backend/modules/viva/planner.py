"""
Stored session -> Expectimax state -> the next turn (no AI, deterministic).

The options are the question set's CSP-SELECTED questions that are VALID NOW
(viva_questions/validity.py); an invalid question is never asked, and the
search can only pick among these options and their stored follow-ups.
"""

from dataclasses import dataclass

from sqlalchemy.orm import Session

from backend.modules.documents.models import ThesisDocument
from backend.modules.viva.bkt import BKTParams
from backend.modules.viva.expectimax import Decision, Option, State, UtilityWeights, decide
from backend.modules.viva_questions import repository as question_repository
from backend.modules.viva_questions import rules as question_rules, selection, validity
from backend.modules.viva_questions.models import QuestionSet

DEFAULT_DEPTH = 2
DEFAULT_MAX_TURNS = 10
DEFAULT_MAX_FOLLOW_UPS = 1


def default_config(max_turns: int = DEFAULT_MAX_TURNS, question_ids: list[int] | None = None) -> dict:
    """The session's immutable configuration, including its question snapshot (written once, at creation)."""
    return {"bkt": BKTParams().as_dict(), "utility": UtilityWeights().as_dict(), "depth": DEFAULT_DEPTH,
            "max_turns": max_turns, "max_follow_ups": DEFAULT_MAX_FOLLOW_UPS,
            "question_ids": list(question_ids or [])}


def params_of(config: dict) -> tuple[BKTParams, UtilityWeights]:
    bkt = {k: v for k, v in config["bkt"].items() if k != "version"}
    weights = {k: v for k, v in config["utility"].items() if k != "version"}
    return BKTParams(**bkt), UtilityWeights(**weights)


@dataclass
class Options:
    options: list[Option]
    candidates: dict                       # candidate id -> QuestionCandidate
    invalid: int


def snapshot_of(config: dict) -> list[int] | None:
    """The session's question ids in rank order, frozen at creation (None: a session from before snapshots)."""
    ids = config.get("question_ids")
    return list(ids) if ids is not None else None


def options_now(db: Session, question_set: QuestionSet, document: ThesisDocument,
                question_ids: list[int] | None = None) -> Options:
    """
    The questions that may be asked NOW. With `question_ids` (a session's
    snapshot) exactly those, ranked by their snapshot order, whatever the set's
    selection flags say today: a reselection never changes an open session.
    Without it (starting a session) the set's currently selected questions.
    Validity is ALWAYS re-checked: a snapshot never makes an invalid question
    (changed evidence, retracted or removed work) valid again.
    """
    texts, works = selection.page_texts(db, document.id), selection.works_by_id(db, document.id)
    current = question_set.content_fingerprint == document.content_fingerprint
    if question_ids is None:
        loaded = question_repository.load_candidates(db, question_set.id, only_selected=True)
        rank = {e.candidate.id: e.candidate.selection_rank for e in loaded}
    else:
        loaded = question_repository.load_candidates(db, question_set.id, ids=question_ids)
        rank = {question_id: index for index, question_id in enumerate(question_ids, start=1)}
    options, candidates, invalid = [], {}, 0
    for entry in sorted(loaded, key=lambda e: rank[e.candidate.id]):
        c = entry.candidate
        candidates[c.id] = c
        if validity.problems(entry.evidence, entry.references, texts, works, current):
            invalid += 1
            continue
        # only follow-ups phrased as direct questions to the student count (viva_questions/rules.py)
        options.append(Option(c.id, c.aspect, rank[c.id], len(question_rules.askable_follow_ups(c.follow_ups))))
    return Options(options, candidates, invalid)


def state_of(config: dict, mastery: dict, observations: dict, turns: list) -> State:
    asked = frozenset(t.candidate_id for t in turns if t.kind == "question")
    last = turns[-1] if turns else None
    current = last.candidate_id if last is not None and last.evaluation_status in ("evaluated", "skipped_invalid") \
        else None
    follow_ups_used = 0
    for turn in reversed(turns):
        if turn.kind == "question":
            break
        follow_ups_used += 1
    assessed = frozenset(aspect for aspect, counts in observations.items() if sum(counts.values()) > 0)
    return State(mastery=dict(mastery), assessed=assessed, asked=asked, current=current,
                 follow_ups_used=follow_ups_used, last_outcome=last.outcome if last is not None else None,
                 turns_left=config["max_turns"] - len(turns))


def next_move(config: dict, mastery: dict, observations: dict, turns: list, options: list[Option]) -> Decision:
    params, weights = params_of(config)
    full = {**{o.aspect: params.p_init for o in options}, **mastery}
    state = state_of(config, full, observations, turns)
    return decide(state, options, config["depth"], params, weights, config["max_follow_ups"])


def turn_fields(decision: Decision, candidates: dict, turns: list) -> dict:
    """Columns of the turn the decision creates (prompt text is the stored question or follow-up)."""
    move = decision.move
    candidate = candidates[move.question_id]
    if move.kind == "follow_up":
        used = 0
        for turn in reversed(turns):
            if turn.kind == "question":
                break
            used += 1
        index, prompt = question_rules.askable_follow_ups(candidate.follow_ups)[used]   # stored index kept
    else:
        index, prompt = None, candidate.text
    return {"candidate_id": candidate.id, "kind": "question" if move.kind == "ask" else "follow_up",
            "follow_up_index": index, "aspect": candidate.aspect, "examiner": candidate.examiner,
            "prompt_text": prompt[:400],
            "decision": {"move": move.kind, "expected_value": round(decision.value, 6),
                         "alternatives": decision.alternatives}}
