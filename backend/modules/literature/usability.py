"""
The ONE rule for "may this work be used as literature?" (questions, validity, the view).

  * a retracted work is never usable;
  * with LITERATURE_TRUST_SOURCES=true (the default, a product decision of
    2026-11-29) every other work found in OpenAlex or Crossref is usable: these
    are established scholarly indexes, and their metadata is used as returned;
  * with LITERATURE_TRUST_SOURCES=false only Crossref-verified works are usable
    (the original, stricter rule).
The stored `verification` column is never rewritten: it still says honestly
whether Crossref confirmed the metadata.
"""


def trust_sources() -> bool:
    from backend.config import settings
    return settings.literature_trust_sources


def is_usable(work) -> bool:
    if work.retracted:
        return False
    return work.verification == "crossref_verified" or trust_sources()
