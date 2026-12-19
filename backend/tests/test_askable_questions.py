"""
Only direct questions to the student are ever asked (2026-11-30). A follow-up the model
wrote as a note to the examiner ("Ask how the instrument was validated ...") is dropped when
questions are prepared and is never chosen as a viva turn, also for question sets stored
before the rule existed. Pure functions; no AI, no database.
"""

from types import SimpleNamespace

import pytest

from backend.modules.viva import planner
from backend.modules.viva_questions import rules


@pytest.mark.parametrize("text, askable", [
    ("How did you check that the questionnaire was valid for first-year students?", True),
    ("Why was a randomised design not possible here?", True),
    ("What would a control group have changed?", True),
    ("Ask how the chosen self-efficacy instrument was validated for first-year students.", False),
    ("Ask how the chosen self-efficacy instrument was validated for first-year students?", False),
    ("Probe whether attrition biased the results?", False),
    ("Follow up on the sampling strategy?", False),
    ("Have the student justify the sample size?", False),
    ("Explain the sampling strategy.", False),                # not a question
    ("Why?", False),                                         # too short to be meaningful
])
def test_only_direct_questions_are_askable(text, askable):
    assert rules.is_askable(text) is askable


def test_askable_follow_ups_keep_their_stored_index():
    stored = ["Ask how the instrument was validated.", "How did you validate the instrument?",
              "Probe the attrition.", "What explains the drop-out of seven students?"]
    assert rules.askable_follow_ups(stored) == [(1, "How did you validate the instrument?"),
                                                (3, "What explains the drop-out of seven students?")]


def test_a_main_question_written_as_an_instruction_is_dropped():
    good = SimpleNamespace(text="Why did you choose a one-group design?", thesis_evidence=[SimpleNamespace(start_offset=0)])
    bad = SimpleNamespace(text="Ask why a one-group design was chosen?", thesis_evidence=[SimpleNamespace(start_offset=0)])
    kept, dropped = rules.check([good, bad])
    assert kept == [good] and dropped == {"not_a_question": 1}


def test_the_viva_never_asks_a_stored_instruction_as_a_follow_up():
    """A question set stored BEFORE the rule may contain 'Ask how ...': the planner skips it."""
    candidate = SimpleNamespace(id=5, aspect="methodology", examiner="research_methodologist",
                                text="Why did you choose a one-group design?",
                                follow_ups=["Ask how the chosen self-efficacy instrument was validated for first-year students.",
                                            "How did you check the questionnaire's reliability?"])
    decision = SimpleNamespace(move=SimpleNamespace(kind="follow_up", question_id=5), value=0.4, alternatives=[])
    turns = [SimpleNamespace(kind="question")]                      # the main question was just asked
    fields = planner.turn_fields(decision, {5: candidate}, turns)
    assert fields["prompt_text"] == "How did you check the questionnaire's reliability?"
    assert fields["follow_up_index"] == 1                           # the stored index of that follow-up
    assert len(rules.askable_follow_ups(candidate.follow_ups)) == 1  # what Expectimax is offered
