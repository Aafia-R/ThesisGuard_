"""
Which question categories and examiner perspectives each aspect may use.

The three examiners (project spec, section 2):
  research_methodologist  design, sampling, validity, statistics, method limits
  research_critic         gap, novelty, contribution, alternatives, unsupported claims
  technical_examiner      algorithms, architecture, implementation, metrics, failure cases
A candidate's category and examiner are restricted per aspect in its output
schema, so the model cannot file, e.g., a methodology question under the
technical examiner for a literature-gap aspect.
"""

EXAMINERS = ("research_methodologist", "research_critic", "technical_examiner")
DIFFICULTIES = ("justify", "probe", "challenge")

ASPECT_QUESTIONS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "research_problem": (("problem_justification",), ("research_critic", "research_methodologist")),
    "literature_gap": (("gap_novelty",), ("research_critic",)),
    "methodology": (("methodology",), ("research_methodologist",)),
    "technical_design": (("technical_design",), ("technical_examiner",)),
    "results": (("results",), ("technical_examiner", "research_methodologist", "research_critic")),
    "limitations": (("validity", "limitations"), ("research_methodologist", "research_critic")),
    "contributions": (("contributions", "future_work"), ("research_critic", "technical_examiner")),
}

ALL_CATEGORIES = tuple(sorted({c for categories, _ in ASPECT_QUESTIONS.values() for c in categories}))
