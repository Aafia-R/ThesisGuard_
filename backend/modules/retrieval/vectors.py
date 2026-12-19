"""
Stored chunk vectors for hybrid search: embed each chunk ONCE, keep the vector
in document_chunk_embeddings, reuse it on every later search.

A stored vector is reused only when its model id AND the SHA-256 of the exact
text that was embedded still match, so a re-processed, rebuilt or re-chunked
thesis is re-embedded automatically (only the chunks that changed).

Everything here is best-effort: any failure returns None and search keeps
working with BM25 alone.
"""

import hashlib
import logging
from datetime import datetime, timezone

from sqlalchemy import delete, select

from backend.database.connection import ImmediateSessionLocal, SessionLocal
from backend.modules.retrieval import embeddings
from backend.modules.retrieval.models import DocumentChunkEmbedding
from backend.shared.safe_logging import describe_exception

logger = logging.getLogger(__name__)


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_or_embed(document_id: int, chunk_indexes: list[int], texts: list[str],
                  read_session_factory=SessionLocal, write_session_factory=ImmediateSessionLocal):
    """Vectors (n x 384 float32, row i = texts[i]) or None if embeddings are unavailable."""
    import numpy as np

    if not texts:
        return None
    try:
        embedder = embeddings.get_embedder()
    except embeddings.EmbeddingsUnavailable:
        return None

    try:
        hashes = [text_hash(text) for text in texts]
        session = read_session_factory()
        try:
            stored = {
                row.chunk_index: row for row in session.scalars(
                    select(DocumentChunkEmbedding).where(
                        DocumentChunkEmbedding.document_id == document_id,
                        DocumentChunkEmbedding.model_id == embeddings.MODEL_ID))
            }
        finally:
            session.close()

        vectors = np.zeros((len(texts), embeddings.DIMENSIONS), dtype=np.float32)
        missing = []
        for position, (chunk_index, digest) in enumerate(zip(chunk_indexes, hashes)):
            row = stored.get(chunk_index)
            if row is not None and row.text_sha256 == digest and row.dimensions == embeddings.DIMENSIONS:
                vectors[position] = np.frombuffer(row.vector, dtype="<f4")
            else:
                missing.append(position)

        if missing:
            vectors[missing] = embedder.embed_passages([texts[p] for p in missing])
            _store(document_id, chunk_indexes, hashes, vectors, write_session_factory)
        return vectors
    except Exception as error:
        logger.warning("Embeddings for document %s unavailable; using BM25 only. %s",
                       document_id, describe_exception(error))
        return None


def _store(document_id, chunk_indexes, hashes, vectors, write_session_factory) -> None:
    """Replace this document's vectors for the current model. A failure (e.g. the
    document was deleted meanwhile) only means they are recomputed next time."""
    now = datetime.now(timezone.utc)
    session = write_session_factory()
    try:
        with session.begin():
            session.execute(delete(DocumentChunkEmbedding).where(
                DocumentChunkEmbedding.document_id == document_id,
                DocumentChunkEmbedding.model_id == embeddings.MODEL_ID))
            session.add_all([
                DocumentChunkEmbedding(
                    document_id=document_id, model_id=embeddings.MODEL_ID, chunk_index=chunk_index,
                    text_sha256=digest, dimensions=embeddings.DIMENSIONS,
                    vector=vector.astype("<f4").tobytes(), created_at=now)
                for chunk_index, digest, vector in zip(chunk_indexes, hashes, vectors)
            ])
    except Exception as error:
        logger.info("Could not store embeddings for document %s (recomputed next time). %s",
                    document_id, describe_exception(error))
    finally:
        session.close()
