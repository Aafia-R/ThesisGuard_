"""
Depth-limited Expectimax for the next examiner move (CP11). Pure.

Decision nodes (the examiner, MAX): the possible moves are
  * ask(q)       one of the CSP-SELECTED, currently VALID questions not yet asked;
  * follow_up    the next stored follow-up direction of the question just
                 answered (at most `max_follow_ups` per question).
Nothing else can be chosen: the search never invents a question.

Chance nodes (the student): the answer is strong / partial / weak with
probabilities from BKT's prediction for the move's aspect (bkt.predict).
The mastery estimate is then updated with bkt.update, exactly as a real
answer would update it.

Utility of one step (all weights are configurable, versioned assumptions):
  info      w_info * (H(p) - H(p'))       entropy reduction of the aspect's
                                          mastery belief: how much the answer
                                          teaches us about the student
  coverage  w_coverage * [aspect not yet assessed]
  weakness  w_weakness * (1 - p)          focus on aspects likely not mastered
  probe     w_follow_up * [follow-up after a partial or weak answer]
                                          (project spec: a vague or incorrect
                                          answer deserves a probing follow-up)
Value(state, depth) = max over moves of sum over outcomes of
                      P(outcome) * (utility + Value(next state, depth - 1)),
and 0 at depth 0, when no move remains, or when the turn budget is used.
Ties are broken deterministically: follow-up first, then the lowest CSP rank.
"""

import math
from dataclasses import asdict, dataclass, field, replace

from backend.modules.viva.bkt import OUTCOMES, BKTParams, predict, update

EXPECTIMAX_VERSION = 1


@dataclass(frozen=True)
class UtilityWeights:
    info: float = 1.0
    coverage: float = 0.5
    weakness: float = 0.3
    follow_up: float = 0.2

    def as_dict(self) -> dict:
        return {"version": EXPECTIMAX_VERSION, **asdict(self)}


@dataclass(frozen=True)
class Option:
    """A selected, valid question the examiner may ask."""
    question_id: int
    aspect: str
    rank: int
    follow_ups: int                       # how many follow-up directions it has


@dataclass(frozen=True)
class State:
    mastery: dict                         # aspect -> P(K)
    assessed: frozenset                   # aspects with at least one evaluated answer
    asked: frozenset                      # question ids already asked
    current: int | None = None            # question id just answered
    follow_ups_used: int = 0
    last_outcome: str | None = None
    turns_left: int = 1


@dataclass(frozen=True)
class Move:
    kind: str                             # "ask" | "follow_up"
    question_id: int
    aspect: str
    rank: int


@dataclass
class Decision:
    move: Move | None
    value: float
    alternatives: list[dict] = field(default_factory=list)


def entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def moves(state: State, options: dict[int, Option], max_follow_ups: int) -> list[Move]:
    found = []
    if state.current is not None and state.current in options:
        current = options[state.current]
        if state.follow_ups_used < min(max_follow_ups, current.follow_ups):
            found.append(Move("follow_up", current.question_id, current.aspect, current.rank))
    for option in sorted(options.values(), key=lambda o: o.rank):
        if option.question_id not in state.asked:
            found.append(Move("ask", option.question_id, option.aspect, option.rank))
    return found


def utility(state: State, move: Move, p_after: float, weights: UtilityWeights) -> float:
    p = state.mastery[move.aspect]
    value = weights.info * (entropy(p) - entropy(p_after))
    value += weights.coverage * (move.aspect not in state.assessed)
    value += weights.weakness * (1 - p)
    if move.kind == "follow_up" and state.last_outcome in ("partial", "weak"):
        value += weights.follow_up
    return value


def after(state: State, move: Move, outcome: str, p_after: float) -> State:
    mastery = {**state.mastery, move.aspect: p_after}
    if move.kind == "follow_up":
        return replace(state, mastery=mastery, assessed=state.assessed | {move.aspect},
                       follow_ups_used=state.follow_ups_used + 1, last_outcome=outcome,
                       turns_left=state.turns_left - 1)
    return replace(state, mastery=mastery, assessed=state.assessed | {move.aspect},
                   asked=state.asked | {move.question_id}, current=move.question_id, follow_ups_used=0,
                   last_outcome=outcome, turns_left=state.turns_left - 1)


def q_value(state: State, move: Move, depth: int, options, params: BKTParams, weights: UtilityWeights,
            max_follow_ups: int) -> float:
    """Chance node: expected utility of `move` plus the best continuation."""
    p = state.mastery[move.aspect]
    total = 0.0
    for outcome, probability in predict(p, params).items():
        if probability <= 0:
            continue
        p_after = update(p, outcome, params)
        nxt = after(state, move, outcome, p_after)
        total += probability * (utility(state, move, p_after, weights)
                                + value(nxt, depth - 1, options, params, weights, max_follow_ups))
    return total


def value(state: State, depth: int, options, params: BKTParams, weights: UtilityWeights, max_follow_ups: int) -> float:
    if depth <= 0 or state.turns_left <= 0:
        return 0.0
    candidates = moves(state, options, max_follow_ups)
    if not candidates:
        return 0.0
    return max(q_value(state, m, depth, options, params, weights, max_follow_ups) for m in candidates)


def decide(state: State, options: list[Option], depth: int, params: BKTParams, weights: UtilityWeights,
           max_follow_ups: int) -> Decision:
    by_id = {o.question_id: o for o in options}
    if state.turns_left <= 0:
        return Decision(None, 0.0)
    scored = [(q_value(state, m, depth, by_id, params, weights, max_follow_ups), m)
              for m in moves(state, by_id, max_follow_ups)]
    if not scored:
        return Decision(None, 0.0)
    scored.sort(key=lambda entry: (-round(entry[0], 12), entry[1].kind != "follow_up", entry[1].rank))
    best_value, best = scored[0]
    alternatives = [{"kind": m.kind, "question_id": m.question_id, "aspect": m.aspect,
                     "expected_value": round(v, 6)} for v, m in scored[:5]]
    return Decision(best, best_value, alternatives)
