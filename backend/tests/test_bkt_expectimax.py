"""
CP11 algorithms (pure, deterministic): BKT with three outcomes and
depth-limited Expectimax. Expected values are computed by hand here.
"""

import math

import pytest

from backend.modules.viva.bkt import OUTCOMES, BKTParams, posterior, predict, update
from backend.modules.viva.expectimax import (
    Option, State, UtilityWeights, decide, entropy, moves, q_value, utility)

P = BKTParams()


# --- BKT ------------------------------------------------------------------------------------------------


def test_emissions_are_distributions_and_identifiable():
    for known in (True, False):
        assert math.isclose(sum(P.emission(o, known) for o in OUTCOMES), 1.0)
    assert P.emission("strong", True) > P.emission("strong", False)
    assert P.emission("weak", True) < P.emission("weak", False)


def test_hand_computed_updates():
    # strong: 0.65*0.3 / (0.65*0.3 + 0.15*0.7) = 0.195 / 0.3 = 0.65; learning: 0.65 + 0.35*0.1 = 0.685
    assert math.isclose(posterior(0.3, "strong", P), 0.65)
    assert math.isclose(update(0.3, "strong", P), 0.685)
    # weak: 0.1*0.3 / (0.03 + 0.55*0.7) = 0.03 / 0.415
    assert math.isclose(posterior(0.3, "weak", P), 0.03 / 0.415)
    assert math.isclose(update(0.3, "weak", P), 0.03 / 0.415 + (1 - 0.03 / 0.415) * 0.1)
    # partial: 0.25*0.3 / (0.075 + 0.3*0.7)
    assert math.isclose(posterior(0.3, "partial", P), 0.075 / 0.285)


def test_prediction_sums_to_one_and_follows_mastery():
    for p in (0.0, 0.2, 0.5, 0.9, 1.0):
        predicted = predict(p, P)
        assert math.isclose(sum(predicted.values()), 1.0)
    assert predict(0.9, P)["strong"] > predict(0.1, P)["strong"]
    assert predict(0.9, P)["weak"] < predict(0.1, P)["weak"]


@pytest.mark.parametrize("p", [0.05, 0.3, 0.5, 0.8, 0.95])
def test_strong_raises_and_weak_lowers_belief(p):
    no_learning = BKTParams(learn=0.0)
    assert posterior(p, "strong", no_learning) > p > posterior(p, "weak", no_learning)


def test_repeated_evidence_converges():
    p = P.p_init
    for _ in range(10):
        p = update(p, "strong", P)
    assert p > 0.99
    q = P.p_init
    for _ in range(10):
        q = update(q, "weak", P)
    assert q < 0.25                                   # learning keeps it above 0, weak answers keep it low


@pytest.mark.parametrize("kwargs", [dict(slip=1.2), dict(guess=0.7, partial_unknown=0.4),
                                    dict(guess=0.7), dict(slip=0.6)])
def test_unidentifiable_or_invalid_parameters_are_refused(kwargs):
    with pytest.raises(ValueError):
        BKTParams(**kwargs)


# --- Expectimax ---------------------------------------------------------------------------------------


def state(mastery, assessed=(), asked=(), current=None, follow_ups_used=0, last=None, turns=5):
    return State(dict(mastery), frozenset(assessed), frozenset(asked), current, follow_ups_used, last, turns)


def test_entropy():
    assert entropy(0.5) == 1.0 and entropy(0.0) == entropy(1.0) == 0.0


def test_one_step_value_by_hand():
    weights = UtilityWeights()
    option = Option(1, "methodology", 1, 0)
    s = state({"methodology": 0.3})
    expected = 0.0
    for outcome, probability in predict(0.3, P).items():
        p_after = update(0.3, outcome, P)
        expected += probability * (weights.info * (entropy(0.3) - entropy(p_after)) + weights.coverage
                                   + weights.weakness * 0.7)
    decision = decide(s, [option], 1, P, weights, 1)
    assert decision.move.question_id == 1 and math.isclose(decision.value, expected)


def test_two_step_value_with_a_follow_up_by_hand():
    weights, option = UtilityWeights(), Option(1, "methodology", 1, 1)
    s = state({"methodology": 0.3})
    ask = next(m for m in moves(s, {1: option}, 1) if m.kind == "ask")
    expected = 0.0
    for outcome, probability in predict(0.3, P).items():
        p1 = update(0.3, outcome, P)
        step = utility(s, ask, p1, weights)
        after_first = state({"methodology": p1}, {"methodology"}, {1}, current=1, last=outcome, turns=4)
        follow = moves(after_first, {1: option}, 1)[0]
        assert follow.kind == "follow_up"
        second = sum(q * utility(after_first, follow, update(p1, o2, P), weights) for o2, q in predict(p1, P).items())
        expected += probability * (step + second)
    assert math.isclose(q_value(s, ask, 2, {1: option}, P, weights, 1), expected)


def test_coverage_prefers_an_unassessed_aspect():
    options = [Option(1, "methodology", 1, 0), Option(2, "results", 2, 0)]
    s = state({"methodology": 0.3, "results": 0.3}, assessed={"methodology"})
    assert decide(s, options, 1, P, UtilityWeights(), 1).move.question_id == 2
    # With two moves left both orders collect the same coverage bonus: a genuine tie, broken by CSP rank.
    two = decide(s, options, 2, P, UtilityWeights(), 1)
    assert math.isclose(two.alternatives[0]["expected_value"], two.alternatives[1]["expected_value"])
    assert two.move.question_id == 1
    # ... unless only one turn is left in the session: then coverage decides again.
    last_turn = state({"methodology": 0.3, "results": 0.3}, assessed={"methodology"}, turns=1)
    assert decide(last_turn, options, 2, P, UtilityWeights(), 1).move.question_id == 2


def test_weakness_focus_prefers_the_weaker_aspect():
    options = [Option(1, "methodology", 1, 0), Option(2, "results", 2, 0)]
    s = state({"methodology": 0.9, "results": 0.2}, assessed={"methodology", "results"})
    weights = UtilityWeights(info=0.0, coverage=0.0, weakness=1.0, follow_up=0.0)
    assert decide(s, options, 1, P, weights, 1).move.question_id == 2


def test_a_vague_answer_earns_a_follow_up_and_a_strong_one_moves_on():
    options = [Option(1, "methodology", 1, 1), Option(2, "results", 2, 1)]
    weights = UtilityWeights(info=0.0, coverage=0.3, weakness=0.0, follow_up=0.5)
    after_partial = state({"methodology": 0.3, "results": 0.3}, {"methodology"}, {1}, current=1, last="partial")
    assert decide(after_partial, options, 1, P, weights, 1).move.kind == "follow_up"
    after_strong = state({"methodology": 0.7, "results": 0.3}, {"methodology"}, {1}, current=1, last="strong")
    move = decide(after_strong, options, 1, P, weights, 1).move
    assert (move.kind, move.question_id) == ("ask", 2)


def test_moves_are_limited_to_the_options_and_the_follow_up_budget():
    options = {1: Option(1, "methodology", 1, 2), 3: Option(3, "results", 2, 0)}
    s = state({"methodology": 0.5, "results": 0.5}, {"methodology"}, {1}, current=1, follow_ups_used=1, last="weak")
    assert [(m.kind, m.question_id) for m in moves(s, options, 1)] == [("ask", 3)]          # budget of 1 used
    assert [(m.kind, m.question_id) for m in moves(s, options, 2)] == [("follow_up", 1), ("ask", 3)]
    gone = state({"methodology": 0.5}, current=7, last="weak")                              # 7 is not an option
    assert all(m.question_id in options for m in moves(gone, options, 1))


def test_no_move_without_turns_or_options_and_determinism():
    options = [Option(1, "methodology", 1, 0), Option(2, "methodology", 2, 0)]
    assert decide(state({"methodology": 0.3}, turns=0), options, 2, P, UtilityWeights(), 1).move is None
    assert decide(state({"methodology": 0.3}, asked={1, 2}), options, 2, P, UtilityWeights(), 1).move is None
    first = decide(state({"methodology": 0.3}), options, 2, P, UtilityWeights(), 1)
    assert first.move.question_id == 1                                   # equal values: lowest CSP rank
    assert decide(state({"methodology": 0.3}), list(reversed(options)), 2, P, UtilityWeights(), 1).move == first.move
    assert first.alternatives and first.alternatives[0]["question_id"] == 1
