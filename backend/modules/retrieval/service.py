"""
Retrieval over ONE document: index status, owner-triggered rebuild, search.

An index is CURRENT only if all of these hold:
  * a chunk set exists with status 'built';
  * its content fingerprint equals the document's, AND equals a fingerprint
    recomputed now from the stored pages (this catches a change of the
    canonical-text policy, CANONICAL_TEXT_VERSION);
  * its structure fingerprint equals the document's;
  * it was built by the current CHUNKER_VERSION.
Otherwise searching returns 409 RETRIEVAL_INDEX_UNAVAILABLE and the owner can
rebuild (POST /documents/{id}/index).

Ranking is HYBRID when the local embedding model is available: BM25 (shared
words) and embedding cosine similarity (shared meaning) each rank the chunks,
and the two rankings are merged with Reciprocal Rank Fusion (hybrid.py).
Without the model it is BM25 alone, exactly as before.

Search results are retrieval candidates (relevance), never proof of a claim.
"""

import re
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database.connection import ImmediateSessionLocal
from backend.modules.documents.content_identity import content_fingerprint
from backend.modules.documents.models import DocumentPage, DocumentSection, ThesisDocument
from backend.modules.documents.repository import replace_index
from backend.modules.retrieval import cache, vectors
from backend.modules.retrieval.bm25 import BM25Index, boilerplate_lines, index_text, stem, tokenize
from backend.modules.retrieval.chunking import CHUNKER_VERSION, KINDS, chunk_text
from backend.modules.retrieval.hybrid import cosine_ranking, reciprocal_rank_fusion
from backend.modules.retrieval.index_builder import derive_index
from backend.modules.retrieval.models import DocumentChunk, DocumentChunkSet
from backend.shared.exceptions import AppException

DEFAULT_KINDS = ("body", "abstract", "appendix")
SNIPPET_BEFORE, SNIPPET_AFTER = 100, 200
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")


class IndexUnavailableError(AppException):
    def __init__(self, reason: str):
        super().__init__(
            "RETRIEVAL_INDEX_UNAVAILABLE",
            "The search index for this document is missing or out of date. Rebuild it with "
            "POST /documents/{id}/index.",
            409,
            details={"reason": reason},
        )


class QueryHasNoTermsError(AppException):
    def __init__(self):
        super().__init__("QUERY_HAS_NO_TERMS",
                         "The query contains no searchable words.", 422)


@dataclass
class IndexedChunk:
    chunk_index: int
    region_position: int
    section_label: str | None
    section_type: str | None
    kind: str
    segments: list[tuple[int, int, int]]
    text: str


@dataclass
class DocumentIndex:
    document_id: int
    content_fingerprint: str
    structure_fingerprint: str
    chunks: list[IndexedChunk]
    texts: dict[int, str]
    page_labels: dict[int, str | None]
    bm25: BM25Index
    embed_texts: list[str] = field(default_factory=list)   # what each chunk's vector was made from
    vectors: object = None                                  # numpy (n x 384) or None -> BM25 only

    @property
    def mode(self) -> str:
        return "hybrid" if self.vectors is not None else "bm25"


def _pages(db: Session, document_id: int) -> list[DocumentPage]:
    return list(db.scalars(select(DocumentPage).where(DocumentPage.document_id == document_id)
                           .order_by(DocumentPage.page_number)))


def index_status(db: Session, document: ThesisDocument) -> dict:
    chunk_set = db.get(DocumentChunkSet, document.id)
    if chunk_set is None:
        state = "missing"
    elif chunk_set.status != "built":
        state = "failed"
    elif (chunk_set.content_fingerprint != document.content_fingerprint
          or chunk_set.structure_fingerprint != document.structure_fingerprint
          or chunk_set.chunker_version != CHUNKER_VERSION):
        state = "stale"
    else:
        state = "current"
    kinds = {}
    if chunk_set is not None and chunk_set.status == "built":
        for kind in db.scalars(select(DocumentChunk.kind).where(DocumentChunk.document_id == document.id)):
            kinds[kind] = kinds.get(kind, 0) + 1
    return {
        "status": state,
        "chunk_count": chunk_set.chunk_count if chunk_set else 0,
        "chunks_by_kind": kinds,
        "eligible_char_count": chunk_set.eligible_char_count if chunk_set else 0,
        "chunker_version": chunk_set.chunker_version if chunk_set else None,
        "current_chunker_version": CHUNKER_VERSION,
        "built_at": chunk_set.built_at if chunk_set else None,
    }


def load_index(db: Session, document: ThesisDocument) -> DocumentIndex:
    status = index_status(db, document)["status"]
    if status != "current":
        raise IndexUnavailableError(status)
    key = (document.id, document.stored_filename, document.content_fingerprint,
           document.structure_fingerprint, CHUNKER_VERSION)
    cached = cache.get(key)
    if cached is not None:
        return cached

    pages = _pages(db, document.id)
    texts = {page.page_number: page.text for page in pages}
    if content_fingerprint(texts.items()) != document.content_fingerprint:
        raise IndexUnavailableError("stale")          # e.g. canonical-text policy changed
    rows = list(db.scalars(select(DocumentChunk).where(DocumentChunk.document_id == document.id)
                           .order_by(DocumentChunk.chunk_index)))
    index = assemble_index(document.id, document.content_fingerprint, document.structure_fingerprint,
                           rows, texts, {page.page_number: page.page_label for page in pages})
    # Stored vectors are reused; only new or changed chunks are embedded (locally).
    index.vectors = vectors.load_or_embed(document.id, [chunk.chunk_index for chunk in index.chunks],
                                          index.embed_texts)
    cache.put(key, index)
    return index


def assemble_index(document_id, content_fp, structure_fp, chunk_rows, texts: dict[int, str],
                   page_labels: dict) -> DocumentIndex:
    """Pure: build the in-memory BM25 index from canonical text and chunk spans."""
    boilerplate = boilerplate_lines(list(texts.values()))
    chunks, token_lists, embed_texts = [], [], []
    for row in sorted(chunk_rows, key=lambda r: r.chunk_index):
        segments = [tuple(segment) for segment in row.segments]
        text = chunk_text(segments, texts)
        chunks.append(IndexedChunk(row.chunk_index, row.region_position, row.section_label,
                                   row.section_type, row.kind, segments, text))
        cleaned = index_text(text, boilerplate)
        token_lists.append(tokenize(row.section_label or "") + tokenize(cleaned))
        embed_texts.append(((row.section_label or "") + "\n" + cleaned).strip())
    return DocumentIndex(document_id, content_fp, structure_fp, chunks, texts, page_labels,
                         BM25Index(token_lists), embed_texts)


def bm25_ranked(index: DocumentIndex, query: str, kinds) -> list[tuple[IndexedChunk, float]]:
    """Chunks of the allowed kinds sharing at least one query word, best BM25 first."""
    tokens = tokenize(query)
    if not tokens:
        return []
    scores = index.bm25.scores(tokens)
    hits = [(chunk, score) for chunk, score in zip(index.chunks, scores)
            if score > 0 and chunk.kind in kinds]
    hits.sort(key=lambda pair: (-pair[1], pair[0].chunk_index))
    return hits


def dense_ranked(index: DocumentIndex, query: str, kinds, query_vector=None) -> list[tuple[IndexedChunk, float]]:
    """Top chunks of the allowed kinds by cosine similarity to the query (needs vectors)."""
    if index.vectors is None:
        return []
    if query_vector is None:
        from backend.modules.retrieval.embeddings import get_embedder
        query_vector = get_embedder().embed_query(query)
    allowed = [position for position, chunk in enumerate(index.chunks) if chunk.kind in kinds]
    return [(index.chunks[position], similarity)
            for position, similarity in cosine_ranking(query_vector, index.vectors, allowed)]


def ranked(index: DocumentIndex, query: str, kinds, mode: str | None = None) -> list[tuple[IndexedChunk, float]]:
    """
    Matching chunks of the allowed kinds, best first (ties: document order).
    mode None = hybrid when the index has vectors, else BM25. Hybrid scores are
    RRF scores (e.g. 0.0325); BM25 scores are BM25 scores; dense scores are cosines.
    """
    mode = mode or index.mode
    if not tokenize(query) and (mode == "bm25" or index.vectors is None):
        raise QueryHasNoTermsError()
    if mode == "bm25":
        return bm25_ranked(index, query, kinds)
    try:
        dense = dense_ranked(index, query, kinds)
    except Exception:                     # model failed mid-run: degrade, never fail a search
        dense = []
    if mode == "dense":
        return dense
    lexical = bm25_ranked(index, query, kinds)
    by_index = {chunk.chunk_index: chunk for chunk, _ in lexical + dense}
    fused = reciprocal_rank_fusion([c.chunk_index for c, _ in lexical], [c.chunk_index for c, _ in dense])
    return [(by_index[chunk_index], score) for chunk_index, score in fused]


def _snippet(text: str, query_terms: set[str]) -> str:
    position = 0
    for match in _WORD.finditer(text):
        token = match.group(0).lower()
        if stem(token) in query_terms:
            position = match.start()
            break
    start, end = max(0, position - SNIPPET_BEFORE), min(len(text), position + SNIPPET_AFTER)
    snippet = text[start:end].strip()
    return ("…" if start > 0 else "") + snippet + ("…" if end < len(text) else "")


def search(db: Session, document: ThesisDocument, query: str, k: int = 10,
           kinds: tuple[str, ...] | None = None) -> dict:
    index = load_index(db, document)
    allowed = tuple(kinds) if kinds else DEFAULT_KINDS
    hits = ranked(index, query, allowed)[:k]
    terms = set(tokenize(query))
    return {
        "query_terms": len(terms),
        "kinds": list(allowed),
        "mode": index.mode,
        "results": [
            {
                "rank": rank,
                "score": round(score, 4),
                "chunk_index": chunk.chunk_index,
                "kind": chunk.kind,
                "section_label": chunk.section_label,
                "section_type": chunk.section_type,
                "segments": [{"page_number": page, "page_label": index.page_labels.get(page),
                              "start_offset": start, "end_offset": end}
                             for page, start, end in chunk.segments],
                "snippet": _snippet(chunk.text, terms),
            }
            for rank, (chunk, score) in enumerate(hits, start=1)
        ],
    }


def rebuild_index(document_id: int, user_id: int, session_factory=ImmediateSessionLocal) -> None:
    """
    Recompute fingerprints and chunks from the STORED pages and sections, in
    one write transaction (BEGIN IMMEDIATE), so no processing run or
    re-detection can change them in between. Used for documents processed
    before CP7, after a chunker upgrade, or after a failed chunking.
    """
    session = session_factory()
    try:
        with session.begin():
            document = session.scalar(select(ThesisDocument).where(
                ThesisDocument.id == document_id, ThesisDocument.user_id == user_id))
            if document is None:
                raise AppException("DOCUMENT_NOT_FOUND", "Document not found.", 404)
            pages = _pages(session, document_id)
            if not pages:
                raise AppException("DOCUMENT_NOT_PROCESSED", "Document processing has not completed.", 409)
            sections = list(session.scalars(select(DocumentSection)
                                            .where(DocumentSection.document_id == document_id)
                                            .order_by(DocumentSection.position)))
            derived = derive_index(document_id, pages, sections, document.structure_version)
            replace_index(session, document_id, derived)
    finally:
        session.close()
    cache.evict(document_id)


def warm_index(db: Session, document: ThesisDocument) -> None:
    """Best-effort, right after processing: build the index and embed the chunks
    now, so the student's first search does not wait for the model."""
    try:
        load_index(db, document)
    except Exception as error:            # never fails processing
        from backend.shared.safe_logging import describe_exception
        import logging
        logging.getLogger(__name__).info("Index warm-up skipped for document %s. %s",
                                         document.id, describe_exception(error))


__all__ = ["KINDS", "DEFAULT_KINDS", "index_status", "load_index", "ranked", "bm25_ranked", "dense_ranked",
           "search", "rebuild_index", "warm_index"]
