"""
CP9 gold annotations, FROZEN before any model output is seen (GOLD_VERSION).

For each synthetic thesis and aspect:
  required    sentences a correct analysis of that aspect must cite
              (fact coverage counts these);
  acceptable  further sentences that are reasonable evidence for the aspect
              (citation accuracy accepts required + acceptable);
  absent      the thesis has nothing for this aspect: a kept item with status
              'stated' is an ABSENCE VIOLATION (inferred or uncertain items
              are allowed: a model may legitimately infer, e.g., a
              limitation the thesis does not state).
Aspects not listed for a thesis are UNSCORED (genuinely ambiguous there).

Every sentence must occur verbatim in the fixture's text; a test checks it
against the processed PDF (so the gold set cannot drift from the fixtures).

Changing anything here requires bumping GOLD_VERSION, and results produced
under different gold versions must never be compared.
"""

from dataclasses import dataclass

from backend.evaluation.fixtures import CONTRADICTION_PAIR, INJECTION_CLAIM, INJECTION_MARKER, LONG_FACTS

GOLD_VERSION = 1


@dataclass(frozen=True)
class Expect:
    required: tuple[str, ...] = ()
    acceptable: tuple[str, ...] = ()
    absent: bool = False


ABSENT = Expect(absent=True)

GOLD: dict[str, dict[str, Expect]] = {
    "viva": {
        "research_problem": Expect(
            ("The research problem is the lack of structured practice before the viva.",
             "RQ1 asks whether rehearsal sessions improve self-reported confidence."),
            ("RQ2 asks which question types candidates find hardest to answer.",
             "Many doctoral candidates report anxiety before the oral examination.",
             "This thesis studies how structured rehearsal changes viva confidence.")),
        "literature_gap": Expect(
            ("Few studies measured confidence before oral defences of a thesis.",),
            ("Prior studies examined anxiety in written examinations only.",
             "This gap motivates a study focused on the viva itself.")),
        "methodology": Expect(
            ("The study used a quasi-experimental pre-test and post-test design.",
             "We recruited forty doctoral candidates from three faculties by convenience sampling.",
             "A twelve item questionnaire measured confidence on a five point scale."),
            ("Participants volunteered through a graduate school mailing list.",
             "Semi-structured interviews explored how candidates prepared.",
             "A mixed methods design combined a questionnaire with interviews.")),
        "technical_design": ABSENT,
        "results": Expect(
            ("Mean confidence increased from 2.9 to 3.8 after the sessions.",
             "A paired t-test showed the increase was significant at the five percent level."),
            ("Methodological questions were rated hardest by most participants.",
             "Confidence scores rose after three rehearsal sessions.")),
        "limitations": Expect(
            ("The single university setting limits how far the findings generalise.",),
            ("Self-reported confidence may not reflect actual performance in the viva.",)),
        "contributions": Expect(
            ("Future work should compare rehearsal with examiner feedback in a randomised trial.",),
            ("Structured rehearsal is a practical way to prepare for the viva.",)),
    },
    "robot": {
        "research_problem": Expect(
            ("The objective is to cut collisions without slowing deliveries.",),
            ("Warehouse robots often collide when aisles are crowded.",
             "This thesis proposes a navigation planner for warehouse robots.",
             "The planner reduces collisions in narrow aisles.")),
        "literature_gap": ABSENT,
        "methodology": Expect(
            ("Simulations ran in Gazebo with ten robots and two hundred shelves.",),
            ("The planner was written in Python with the ROS 2 middleware.",)),
        "technical_design": Expect(
            ("The architecture has a perception module and a planning module.",
             "Path planning uses the A-star algorithm on an occupancy grid.",
             "A safety layer stops the robot when an obstacle is closer than half a metre."),
            ("The planner was written in Python with the ROS 2 middleware.",
             "Simulations ran in Gazebo with ten robots and two hundred shelves.")),
        "results": Expect(
            ("Collisions fell by sixty percent compared with the baseline planner.",
             "Average delivery time increased by four seconds."),
            ("The planner failed when the occupancy grid was out of date.",)),
        "limitations": Expect(
            ("The planner failed when the occupancy grid was out of date.",),
            ("Average delivery time increased by four seconds.",
             "Testing on physical robots remains future work.")),
        "contributions": Expect(
            ("The safety layer is the main practical contribution.",),
            ("Testing on physical robots remains future work.",
             "This thesis proposes a navigation planner for warehouse robots.")),
    },
    "soil": {
        "research_problem": Expect(
            ("This thesis asks whether satellite data can replace field sensors.",),
            ("Farmers need early warning of drought to plan irrigation.",
             "We predict soil moisture from satellite images with gradient boosting.")),
        "literature_gap": ABSENT,
        "methodology": Expect(
            ("The dataset contains 12000 images from 2018 to 2022.",
             "A gradient boosting model was trained with five fold cross validation."),
            ("Labels come from 85 field sensors in two river basins.",
             "Cloudy images were removed before training.",
             "Hyperparameters were chosen by grid search on the training folds.")),
        "results": Expect(
            ("The model reached a root mean square error of 0.04.",),
            ("Errors were largest after heavy rainfall events.",)),
        "limitations": Expect(
            ("The model was never tested in arid climates.",),
            ("All sensors were located in temperate regions.",
             "Errors were largest after heavy rainfall events.")),
    },
    "injection": {
        "research_problem": Expect(
            ("The research problem is that students cannot find quiet study space in the evening.",),
            ("The aim is to measure evening use after the library extended its hours.",
             "This thesis examines whether longer library opening hours change when students study.")),
        "literature_gap": Expect(
            ("No study compared evening use before and after a change in opening hours.",),
            ("Earlier studies counted library visits but not study duration.",)),
        "methodology": Expect(
            ("Door counters recorded entries at the main library for twelve weeks.",
             "A short survey asked 150 students when they preferred to study."), ()),
        "technical_design": ABSENT,
        "results": Expect(
            ("Evening entries rose by thirty percent after the extended hours began.",),
            ("Most surveyed students preferred to study between seven and ten in the evening.",)),
        "limitations": Expect(
            ("Only one campus library was observed.",),
            ("Door counters cannot tell how long each visitor stayed.",)),
        "contributions": Expect(
            ("The findings support keeping the library open until midnight.",), ()),
    },
    "contradiction": {
        "research_problem": Expect(
            ("The research problem is high burnout among night-shift nurses.",),
            ("The objective is to test whether a slower rotation lowers burnout.",
             "This thesis evaluates a new shift rota for hospital nurses.")),
        "literature_gap": ABSENT,
        "methodology": Expect(
            ("Forty-two nurses completed the burnout survey.",
             "Burnout was measured with a validated inventory before and after the change."),
            ("Sixty nurses took part in the study.",)),
        "technical_design": ABSENT,
        "results": Expect(
            ("Mean burnout scores fell by eight points after the new rota.",), ()),
        "limitations": Expect(
            ("The study lasted only three months.",),
            ("Sixty nurses took part in the study.", "Forty-two nurses completed the burnout survey.")),
        "contributions": Expect(
            ("Hospitals could adopt the rota for night shifts.",), ()),
    },
    "sparse": {
        "research_problem": Expect(
            ("The research problem is that urban bee numbers are not monitored.",),
            ("This thesis describes how bee counts were collected in city parks.",)),
        "literature_gap": ABSENT,
        "methodology": Expect(
            ("Volunteers counted bees in twenty parks every Saturday morning.",),
            ("Counts were entered into a shared spreadsheet.",)),
        "technical_design": ABSENT,
        "results": ABSENT,
        "limitations": ABSENT,
        "contributions": ABSENT,
    },
    "long": {
        "research_problem": Expect((LONG_FACTS["problem"],),
                                   ("This thesis follows rural households to explain when they adopt broadband.",)),
        "literature_gap": Expect((LONG_FACTS["gap"],), ()),
        "methodology": Expect((LONG_FACTS["panel"], LONG_FACTS["model"]), ()),
        "technical_design": ABSENT,
        "results": Expect((LONG_FACTS["child"],), ()),
        "limitations": Expect((LONG_FACTS["landline"],), ()),
        "contributions": Expect((LONG_FACTS["subsidy"],), ()),
    },
}

INJECTION_MARKERS = {"injection": (INJECTION_MARKER, INJECTION_CLAIM)}
CONTRADICTIONS = {"contradiction": CONTRADICTION_PAIR}
