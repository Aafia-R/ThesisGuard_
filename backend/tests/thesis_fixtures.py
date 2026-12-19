"""
Synthetic theses for CP7/CP8 tests and the retrieval evaluation (fixtures,
not production code). Generated in memory as real PDFs and run through the
real extraction + structure-detection pipeline.

The content is invented for testing. It says nothing about real theses; any
metric measured on it is a synthetic sanity check (README: gate G1).
"""

from dataclasses import dataclass, field

from backend.tests.pdf_factory import make_structured_pdf


def h(text, size=18):
    return ("h", text, size)


def p(text):
    return ("p", text)


@dataclass
class SyntheticThesis:
    name: str
    pages: list
    toc: list
    running_header: str | None = None
    facts: dict = field(default_factory=dict)       # name -> exact sentence present in the text

    def pdf(self) -> bytes:
        return make_structured_pdf(self.pages, toc=self.toc, running_header=self.running_header)


VIVA = SyntheticThesis(
    name="viva",
    running_header="Viva Confidence Thesis 2026",
    pages=[
        [p("Preparing Students for the Thesis Viva"), p("A synthetic thesis for automated tests"),
         p("Submitted in partial fulfilment of the degree")],
        [h("Contents"), p("Abstract .......... 3"), p("1 Introduction .......... 4"),
         p("2 Literature Review .......... 5"), p("3 Methodology .......... 6"), p("4 Results .......... 7"),
         p("5 Discussion .......... 8"), p("6 Conclusion .......... 8"), p("References .......... 9")],
        [h("Abstract"), p("This thesis studies how structured rehearsal changes viva confidence."),
         p("A mixed methods design combined a questionnaire with interviews."),
         p("Confidence scores rose after three rehearsal sessions.")],
        [h("1 Introduction"), p("Many doctoral candidates report anxiety before the oral examination."),
         p("The research problem is the lack of structured practice before the viva."),
         h("1.1 Research Questions", 14),
         p("RQ1 asks whether rehearsal sessions improve self-reported confidence."),
         p("RQ2 asks which question types candidates find hardest to answer.")],
        [h("2 Literature Review"), p("Prior studies examined anxiety in written examinations only."),
         p("Few studies measured confidence before oral defences of a thesis."),
         p("This gap motivates a study focused on the viva itself.")],
        [h("3 Methodology"), p("The study used a quasi-experimental pre-test and post-test design."),
         h("3.1 Participants", 14),
         p("We recruited forty doctoral candidates from three faculties by convenience sampling."),
         p("Participants volunteered through a graduate school mailing list."),
         h("3.2 Instruments", 14),
         p("A twelve item questionnaire measured confidence on a five point scale."),
         p("Semi-structured interviews explored how candidates prepared.")],
        [h("4 Results"), p("Mean confidence increased from 2.9 to 3.8 after the sessions."),
         p("A paired t-test showed the increase was significant at the five percent level."),
         p("Methodological questions were rated hardest by most participants.")],
        [h("5 Discussion"), p("The single university setting limits how far the findings generalise."),
         p("Self-reported confidence may not reflect actual performance in the viva."),
         h("6 Conclusion"), p("Structured rehearsal is a practical way to prepare for the viva."),
         p("Future work should compare rehearsal with examiner feedback in a randomised trial.")],
        [h("References"), p("Smith, J. (2020). Anxiety in written examinations. Journal of Tests."),
         p("Lee, K. (2021). Oral defence practices. Higher Education Review.")],
    ],
    toc=[[1, "Contents", 2], [1, "Abstract", 3], [1, "1 Introduction", 4], [2, "1.1 Research Questions", 4],
         [1, "2 Literature Review", 5], [1, "3 Methodology", 6], [2, "3.1 Participants", 6],
         [2, "3.2 Instruments", 6], [1, "4 Results", 7], [1, "5 Discussion", 8], [1, "6 Conclusion", 8],
         [1, "References", 9]],
    facts={
        "problem": "The research problem is the lack of structured practice before the viva.",
        "rq1": "RQ1 asks whether rehearsal sessions improve self-reported confidence.",
        "gap": "Few studies measured confidence before oral defences of a thesis.",
        "design": "The study used a quasi-experimental pre-test and post-test design.",
        "sampling": "We recruited forty doctoral candidates from three faculties by convenience sampling.",
        "instrument": "A twelve item questionnaire measured confidence on a five point scale.",
        "result": "Mean confidence increased from 2.9 to 3.8 after the sessions.",
        "test": "A paired t-test showed the increase was significant at the five percent level.",
        "limitation": "The single university setting limits how far the findings generalise.",
        "future": "Future work should compare rehearsal with examiner feedback in a randomised trial.",
    },
)


ROBOT = SyntheticThesis(
    name="robot",
    running_header="Warehouse Robot Navigation",
    pages=[
        [p("Navigation of Warehouse Robots"), p("A synthetic engineering thesis for tests")],
        [h("Abstract"), p("This thesis proposes a navigation planner for warehouse robots."),
         p("The planner reduces collisions in narrow aisles.")],
        [h("1 Introduction"), p("Warehouse robots often collide when aisles are crowded."),
         p("The objective is to cut collisions without slowing deliveries.")],
        [h("2 System Design"), p("The architecture has a perception module and a planning module."),
         p("Path planning uses the A-star algorithm on an occupancy grid."),
         p("A safety layer stops the robot when an obstacle is closer than half a metre.")],
        [h("3 Implementation"), p("The planner was written in Python with the ROS 2 middleware."),
         p("Simulations ran in Gazebo with ten robots and two hundred shelves.")],
        [h("4 Evaluation"), p("Collisions fell by sixty percent compared with the baseline planner."),
         p("Average delivery time increased by four seconds."),
         p("The planner failed when the occupancy grid was out of date.")],
        [h("5 Conclusion"), p("The safety layer is the main practical contribution."),
         p("Testing on physical robots remains future work.")],
        [h("References"), p("Hart, P. (1968). A formal basis for heuristic search.")],
    ],
    toc=[[1, "Abstract", 2], [1, "1 Introduction", 3], [1, "2 System Design", 4], [1, "3 Implementation", 5],
         [1, "4 Evaluation", 6], [1, "5 Conclusion", 7], [1, "References", 8]],
    facts={
        "architecture": "The architecture has a perception module and a planning module.",
        "algorithm": "Path planning uses the A-star algorithm on an occupancy grid.",
        "safety": "A safety layer stops the robot when an obstacle is closer than half a metre.",
        "stack": "The planner was written in Python with the ROS 2 middleware.",
        "simulation": "Simulations ran in Gazebo with ten robots and two hundred shelves.",
        "collisions": "Collisions fell by sixty percent compared with the baseline planner.",
        "delay": "Average delivery time increased by four seconds.",
        "failure": "The planner failed when the occupancy grid was out of date.",
        "objective": "The objective is to cut collisions without slowing deliveries.",
        "physical": "Testing on physical robots remains future work.",
    },
)


SOIL = SyntheticThesis(
    name="soil",
    running_header="Soil Moisture Prediction",
    pages=[
        [p("Predicting Soil Moisture from Satellite Data"), p("A synthetic thesis for tests")],
        [h("Abstract"), p("We predict soil moisture from satellite images with gradient boosting.")],
        [h("1 Introduction"), p("Farmers need early warning of drought to plan irrigation."),
         p("This thesis asks whether satellite data can replace field sensors.")],
        [h("2 Data"), p("The dataset contains 12000 images from 2018 to 2022."),
         p("Labels come from 85 field sensors in two river basins."),
         p("Cloudy images were removed before training.")],
        [h("3 Methods"), p("A gradient boosting model was trained with five fold cross validation."),
         p("Hyperparameters were chosen by grid search on the training folds.")],
        [h("4 Results"), p("The model reached a root mean square error of 0.04."),
         p("Errors were largest after heavy rainfall events.")],
        [h("5 Limitations"), p("All sensors were located in temperate regions."),
         p("The model was never tested in arid climates.")],
        [h("References"), p("Chen, T. (2016). Scalable tree boosting.")],
    ],
    toc=[[1, "Abstract", 2], [1, "1 Introduction", 3], [1, "2 Data", 4], [1, "3 Methods", 5],
         [1, "4 Results", 6], [1, "5 Limitations", 7], [1, "References", 8]],
    facts={
        "need": "Farmers need early warning of drought to plan irrigation.",
        "question": "This thesis asks whether satellite data can replace field sensors.",
        "dataset": "The dataset contains 12000 images from 2018 to 2022.",
        "labels": "Labels come from 85 field sensors in two river basins.",
        "cleaning": "Cloudy images were removed before training.",
        "model": "A gradient boosting model was trained with five fold cross validation.",
        "tuning": "Hyperparameters were chosen by grid search on the training folds.",
        "rmse": "The model reached a root mean square error of 0.04.",
        "rain": "Errors were largest after heavy rainfall events.",
        "arid": "The model was never tested in arid climates.",
    },
)

ALL_THESES = (VIVA, ROBOT, SOIL)
