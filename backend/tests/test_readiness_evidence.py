"""
Readiness reflects demonstrated answers only (2026-12-04). A student who answered
"I don't know" must not see a misleading 17%. Pure functions; no AI, no database.
"""

from types import SimpleNamespace

import pytest

from backend.modules.viva import bkt, report
from backend.modules.viva.non_answers import is_non_answer

CONFIG = {"bkt": {"p_init": 0.3}, "utility": {}, "depth": 2}
ASPECTS = ["research_problem", "methodology", "results"]


def build(observations, aspects=ASPECTS):
    turns = [SimpleNamespace(outcome=o, candidate_id=1, aspect=a, addressed_points=[])
             for a, counts in observations.items() for o, n in counts.items() for _ in range(n)]
    mastery = {a: 0.12 for a in observations}           # whatever BKT says, it is not the readiness figure
    return report.build(CONFIG, mastery, observations, aspects, turns, {1: ["a point"]})


def test_all_wrong_answers_give_zero_readiness():
    result = build({"research_problem": {"weak": 3}, "methodology": {"weak": 2}, "results": {"weak": 1}})
    assert result["readiness_score"] <= 0.05
    assert result["readiness_score"] == 0
    assert result["readiness_band"] == "needs_work" and result["readiness_available"]


def test_all_strong_answers_on_every_area_give_high_readiness():
    result = build({"research_problem": {"strong": 2}, "methodology": {"strong": 2}, "results": {"strong": 1}})
    assert result["readiness_score"] == 1.0 and result["readiness_band"] == "ready"


def test_mixed_answers_and_untested_areas_pull_readiness_down():
    # Strong on one area, partial + weak on another, a third never tested (counts as 0).
    result = build({"research_problem": {"strong": 2}, "methodology": {"partial": 2, "weak": 1}})
    # (1.0 + (0.5 + 0.5 + 0) / 3 + 0) / 3 = 0.4444
    assert result["readiness_score"] == pytest.approx(0.4444, abs=1e-4)
    assert result["not_assessed"] == ["results"]
    methodology = next(a for a in result["aspects"] if a["aspect"] == "methodology")
    assert methodology["mastery"] == pytest.approx(0.3333, abs=1e-4) and "bkt_mastery" in methodology


def test_readiness_needs_at_least_five_answers():
    few = build({"research_problem": {"strong": 2}, "methodology": {"strong": 2}})
    assert few["readiness_available"] is False and few["readiness_band"] == "not_enough_answers"
    assert few["min_answers_for_readiness"] == 5


def test_the_users_session_that_showed_17_percent_now_shows_zero():
    # Session 3 on 2026-11-29: one aspect, one answer "dont know" (weak); BKT left 0.165.
    result = report.build(CONFIG, {"research_problem": 0.1650602409638554},
                          {"research_problem": {"strong": 0, "partial": 0, "weak": 1}}, ["research_problem"],
                          [SimpleNamespace(outcome="weak", candidate_id=1, aspect="research_problem", addressed_points=[])],
                          {1: []})
    assert result["readiness_score"] == 0 and result["readiness_available"] is False


@pytest.mark.parametrize("answer", [
    "", "   ", "idk", "I don't know", "dont know", "idont know", "umm do not know much about this",
    "what the hell", "no idea sorry", "Not sure.", "pass", "I can't remember", "Yes.", "Because.",
])
def test_non_answers_are_recognised(answer):
    assert is_non_answer(answer)


@pytest.mark.parametrize("answer", [
    "I chose a one-group design because randomisation was impossible in a single cohort.",
    "I'm not sure, but I think attrition could bias the post-test scores upwards.",
    "The sample was 40 first-year students recruited from two seminars.",
])
def test_real_answers_go_to_the_evaluator(answer):
    assert not is_non_answer(answer)


def test_no_learning_bump_for_a_non_answer():
    params = bkt.BKTParams()
    with_bump = bkt.update(0.3, "weak", params)
    without = bkt.update(0.3, "weak", params, learn=False)
    assert without < with_bump and without == pytest.approx(bkt.posterior(0.3, "weak", params))
