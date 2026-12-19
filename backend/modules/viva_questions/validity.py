"""
Is a stored question still valid NOW? (CP10b selection, reselection, views,
and every CP11 viva turn use this one function.)

A question is valid only if ALL of these hold:
  * its set was generated from the document's CURRENT content fingerprint;
  * it has at least one thesis quote, and every quote's page still exists,
    its offsets are in range, and the SHA-256 of the current text at those
    offsets equals the stored hash;
  * every cited work still exists, is Crossref-verified, is not retracted,
    and its metadata hash (which covers the abstract) is unchanged.
These are HARD constraints: the CSP fixes an invalid question's variable to 0
(never relaxed), and a viva never asks an invalid question.
"""

from backend.modules.literature.usability import is_usable
from backend.modules.evidence.spans import quote_sha256


def problems(evidence_rows, reference_rows, page_texts: dict[int, str], works_by_id: dict,
             set_is_current: bool = True) -> list[str]:
    found: list[str] = []
    if not set_is_current:
        found.append("thesis_changed")
    if not evidence_rows:
        found.append("no_thesis_quote")
    for row in evidence_rows:
        text = page_texts.get(row.page_number)
        if text is None or row.end_offset > len(text) or \
                quote_sha256(text[row.start_offset:row.end_offset]) != row.quote_sha256:
            found.append("thesis_quote_changed")
            break
    for row in reference_rows:
        # works_by_id holds only this document's works, and the schema ties
        # (work_document_id, work_id) to the same document (L1)
        work = works_by_id.get(row.work_id) if row.work_id is not None and row.work_document_id is not None else None
        if work is None:
            found.append("cited_work_removed")
        elif work.retracted:
            found.append("cited_work_retracted")
        elif not is_usable(work):
            found.append("cited_work_unverified")
        elif work.metadata_sha256 != row.work_metadata_sha256:
            found.append("cited_work_changed")
    return list(dict.fromkeys(found))
