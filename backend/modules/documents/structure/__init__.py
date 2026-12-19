"""
Deterministic, explainable detection of a thesis's section structure.

STRUCTURE_ALGORITHM_VERSION is stored on each document as `structure_version`
when its sections are produced. It identifies the detection algorithm AND
the meaning of the stored section fields (including how offsets relate to
the canonical page text). Bump it whenever either changes, including any
change to page_text.canonical_text(); documents with an older version are
then reported as `structure_outdated` and can be re-detected.
"""

STRUCTURE_ALGORITHM_VERSION = 1
