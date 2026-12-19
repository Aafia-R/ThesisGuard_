"""
Optional section-type classification from heading titles.

This is weak evidence and a convenience label, never a requirement: a
thesis with custom section names is detected from layout and numbering,
and its sections simply get section_type = None.
"""

import re

SECTION_TYPES: dict[str, tuple[str, ...]] = {
    "abstract": ("abstract", "summary of the thesis", "executive summary"),
    "acknowledgements": ("acknowledgements", "acknowledgments", "acknowledgement"),
    "table_of_contents": ("table of contents", "contents"),
    "list_of_figures": ("list of figures",),
    "list_of_tables": ("list of tables",),
    "abbreviations": ("list of abbreviations", "abbreviations", "glossary", "nomenclature"),
    "introduction": ("introduction",),
    "background": ("background",),
    "literature_review": (
        "literature review", "review of literature", "review of the literature",
        "review of related literature", "review of related studies",
        "related work", "related works", "theoretical framework", "state of the art",
    ),
    "methodology": (
        "methodology", "research methodology", "methods", "research methods",
        "materials and methods", "research design", "experimental setup",
        "experimental design", "approach",
    ),
    "results": ("results", "findings", "evaluation", "experimental results"),
    "discussion": ("discussion",),
    "conclusion": ("conclusion", "conclusions", "concluding remarks", "summary and conclusions"),
    "future_work": ("future work", "future research", "recommendations"),
    "references": ("references", "bibliography", "works cited", "reference list"),
    "appendix": ("appendix", "appendices", "annex", "annexes"),
}

_NON_WORD = re.compile(r"[^\w\s]")
_SPACES = re.compile(r"\s+")


def normalise_title(text: str) -> str:
    return _SPACES.sub(" ", _NON_WORD.sub(" ", text.lower())).strip()


def classify_title(title: str) -> str | None:
    normalised = normalise_title(title)

    for section_type, phrases in SECTION_TYPES.items():
        for phrase in phrases:
            if normalised == phrase or normalised.startswith(phrase + " "):
                return section_type

    return None
