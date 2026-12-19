"""
Frozen gold queries for the synthetic retrieval evaluation.

GOLD_VERSION 1, written 2026-11-25 BEFORE any retrieval result was seen.
Changing a query or its relevant facts requires bumping GOLD_VERSION and a
README note (so the set is never quietly tuned towards the system).

Categories:
  keyword     shares the key terms of the relevant sentence
  paraphrase  asks for the same information in different words
  section     asks about a whole topic area

Each entry: (thesis name, category, query, [fact keys that are relevant]).
"""

GOLD_VERSION = 1

GOLD = [
    # --- viva -------------------------------------------------------------------------------
    ("viva", "keyword", "research problem structured practice", ["problem"]),
    ("viva", "keyword", "convenience sampling doctoral candidates faculties", ["sampling"]),
    ("viva", "keyword", "twelve item questionnaire five point scale", ["instrument"]),
    ("viva", "keyword", "paired t-test significant", ["test"]),
    ("viva", "keyword", "mean confidence increased", ["result"]),
    ("viva", "keyword", "single university setting generalise", ["limitation"]),
    ("viva", "keyword", "future work randomised trial examiner feedback", ["future"]),
    ("viva", "paraphrase", "how were the people in the study chosen", ["sampling"]),
    ("viva", "paraphrase", "what statistical analysis was applied", ["test"]),
    ("viva", "paraphrase", "what is missing from earlier research", ["gap"]),
    ("viva", "paraphrase", "why might the conclusions not transfer to other places", ["limitation"]),
    ("viva", "section", "research questions", ["rq1"]),
    ("viva", "section", "study design methodology", ["design"]),
    # --- robot ------------------------------------------------------------------------------
    ("robot", "keyword", "A-star algorithm occupancy grid", ["algorithm"]),
    ("robot", "keyword", "perception module planning module architecture", ["architecture"]),
    ("robot", "keyword", "ROS 2 middleware Python", ["stack"]),
    ("robot", "keyword", "Gazebo simulations robots shelves", ["simulation"]),
    ("robot", "keyword", "collisions fell sixty percent baseline", ["collisions"]),
    ("robot", "keyword", "occupancy grid out of date failed", ["failure"]),
    ("robot", "paraphrase", "what software framework was used to build it", ["stack"]),
    ("robot", "paraphrase", "how much slower are deliveries", ["delay"]),
    ("robot", "paraphrase", "when does the approach break down", ["failure"]),
    ("robot", "paraphrase", "what was the goal of the work", ["objective"]),
    ("robot", "section", "evaluation results", ["collisions", "delay"]),
    ("robot", "section", "system design", ["architecture", "algorithm", "safety"]),
    # --- soil -------------------------------------------------------------------------------
    ("soil", "keyword", "dataset 12000 images", ["dataset"]),
    ("soil", "keyword", "labels field sensors river basins", ["labels"]),
    ("soil", "keyword", "gradient boosting five fold cross validation", ["model"]),
    ("soil", "keyword", "grid search hyperparameters", ["tuning"]),
    ("soil", "keyword", "root mean square error", ["rmse"]),
    ("soil", "keyword", "arid climates never tested", ["arid"]),
    ("soil", "paraphrase", "how accurate were the predictions", ["rmse"]),
    ("soil", "paraphrase", "which images were thrown away", ["cleaning"]),
    ("soil", "paraphrase", "where does the model perform worst", ["rain"]),
    ("soil", "paraphrase", "where were the ground truth measurements taken", ["labels"]),
    ("soil", "section", "limitations", ["arid"]),
    ("soil", "section", "methods", ["model", "tuning"]),
]
