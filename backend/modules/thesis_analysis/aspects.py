"""
The seven analysis aspects: what each asks for, which kinds of item it may
return, which section types it reads first, and the fixed BM25 query used to
rank (and, where no typed section exists, to find) relevant chunks.

These are deterministic configuration, not prompts with content: no thesis
text ever appears here.
"""

from dataclasses import dataclass

# Statuses a model may assign; NOT_ASSESSED is only ever set by code.
MODEL_STATUSES = ("stated", "inferred", "contradictory", "uncertain", "missing")
NOT_ASSESSED = "not_assessed"
ALL_STATUSES = MODEL_STATUSES + (NOT_ASSESSED,)
CONFIDENCES = ("low", "medium", "high")
REASONING_REQUIRED = ("inferred", "contradictory", "uncertain")


@dataclass(frozen=True)
class Aspect:
    key: str
    label: str
    kinds: tuple[str, ...]
    target_section_types: tuple[str, ...]
    query: str
    focus: str                       # what the model should look for (no thesis content)

    @property
    def task_name(self) -> str:
        return f"thesis_analysis.{self.key}"


ASPECTS: dict[str, Aspect] = {aspect.key: aspect for aspect in (
    Aspect("research_problem", "Research problem and objectives",
           ("problem", "motivation", "objective", "research_question", "hypothesis"),
           ("abstract", "introduction"),
           "research problem motivation aim objective research question hypothesis",
           "the research problem, its motivation, the objectives, the research questions and any hypotheses"),
    Aspect("literature_gap", "Literature gap and novelty",
           ("gap", "novelty_claim", "related_work_position"),
           ("literature_review", "background", "introduction"),
           "gap prior studies literature novel novelty previous work existing research",
           "the gap in existing research that the thesis claims to address and what it claims is new"),
    Aspect("methodology", "Methodology",
           ("research_design", "data_or_sample", "procedure", "instrument", "analysis_method"),
           ("methodology",),
           "method design sample sampling participants data collection procedure analysis questionnaire dataset",
           "the research design, the data or sample, the procedure, the instruments and the analysis methods"),
    Aspect("technical_design", "Technical design and implementation",
           ("architecture", "algorithm", "implementation", "technical_assumption"),
           (),
           "architecture system design algorithm implementation module model framework planner software",
           "the system architecture, the algorithms, the implementation and the technical assumptions"),
    Aspect("results", "Results and interpretation",
           ("finding", "metric", "interpretation"),
           ("results", "discussion"),
           "results findings accuracy error performance increase decrease significant mean evaluation",
           "the findings, the reported metrics and how the thesis interprets them"),
    Aspect("limitations", "Limitations and threats to validity",
           ("limitation", "threat_to_validity", "assumption"),
           ("discussion", "conclusion", "results", "methodology"),
           "limitation limitations threat validity assumption bias generalise generalize not tested only failed",
           "the limitations, threats to validity and assumptions the thesis acknowledges or that its text shows"),
    Aspect("contributions", "Contributions and future work",
           ("contribution", "practical_application", "future_work"),
           ("abstract", "introduction", "conclusion", "future_work"),
           "contribution contributes propose proposes practical future work recommendation",
           "the claimed contributions, practical applications and proposed future work"),
)}

ALL_KINDS = tuple(sorted({kind for aspect in ASPECTS.values() for kind in aspect.kinds}))
