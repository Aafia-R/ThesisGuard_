"""
Data classification: how sensitive a piece of text is.

Rules (enforced by this module's API, and by tests that scan the codebase):
  * Every uploaded thesis is effectively CONFIDENTIAL. A student's statement
    that the thesis is published is recorded separately as an
    AvailabilityDeclaration and NEVER lowers the effective class.
  * Text derived from classified text (a summary, keywords, a title, a search
    query) keeps the class of its source: derive() copies it, combine() takes
    the strictest. There is no declassification mechanism.
  * ClassifiedText is frozen: its class cannot be changed after creation.
  * Only test/demo fixture code may create SYNTHETIC text, and nothing in
    production code creates PUBLIC_VERIFIED yet (that needs a future,
    explicitly defined verification process).
"""

from dataclasses import dataclass
from enum import Enum, IntEnum


class DataClass(IntEnum):
    """Higher value = stricter. The strictest class always wins."""

    SYNTHETIC = 0          # generated test/demo data (fixtures only)
    PUBLIC_VERIFIED = 1    # independently verified public material (future)
    PERSONAL = 2           # e.g. a student's own answers
    CONFIDENTIAL = 3       # unpublished thesis content: the default

    @property
    def label(self) -> str:
        return self.name.lower()

    @classmethod
    def from_label(cls, label: str) -> "DataClass":
        try:
            return cls[label.upper()]
        except KeyError:
            raise ValueError(f"unknown data class: {label!r}") from None


class AvailabilityDeclaration(str, Enum):
    """
    What the student SAYS about their thesis. Informational only: it is
    shown and stored as a declaration, never used to lower the data class.
    """

    NONE = "none"
    DECLARED_PUBLISHED = "declared_published"


def document_data_class(declaration: AvailabilityDeclaration) -> DataClass:
    """The effective class of an uploaded thesis: always CONFIDENTIAL."""
    return DataClass.CONFIDENTIAL


def is_synthetic(data_class: DataClass) -> bool:
    """True only for generated test/demo data (used by the diagnostics-purpose rule)."""
    return data_class is DataClass.SYNTHETIC


def strictest(*classes: DataClass) -> DataClass:
    if not classes:
        raise ValueError("strictest() needs at least one class")
    return max(classes)


@dataclass(frozen=True)
class ClassifiedText:
    """
    Text together with its data class. AI task inputs accept content only in
    this form, never as a plain str, so a classification cannot be forgotten.
    `origin` is a short trace label (e.g. "document:7/page:24"); it never
    contains content.
    """

    text: str
    data_class: DataClass
    origin: str

    @classmethod
    def confidential(cls, text: str, origin: str) -> "ClassifiedText":
        return cls(text, DataClass.CONFIDENTIAL, origin)

    @classmethod
    def personal(cls, text: str, origin: str) -> "ClassifiedText":
        return cls(text, DataClass.PERSONAL, origin)

    def derive(self, new_text: str, how: str) -> "ClassifiedText":
        """Anything computed from this text keeps this text's class."""
        return ClassifiedText(new_text, self.data_class, f"{self.origin}>{how}")


def combine(parts: list[ClassifiedText], text: str, how: str) -> ClassifiedText:
    """Text built from several sources gets the strictest of their classes."""
    if not parts:
        raise ValueError("combine() needs at least one source")
    return ClassifiedText(
        text,
        strictest(*(part.data_class for part in parts)),
        f"combined({len(parts)})>{how}",
    )
