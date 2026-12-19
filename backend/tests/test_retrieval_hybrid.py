"""
Hybrid search (BM25 + local embeddings, merged with RRF). The fusion maths is
checked against the worked example in docs/guide; storage and fallback use a
tiny fake embedder, so these tests never need the real 130 MB model.
"""

import hashlib

import numpy as np
import pytest

from backend.modules.retrieval import embeddings, vectors
from backend.modules.retrieval.hybrid import RRF_K, cosine_ranking, reciprocal_rank_fusion
from backend.modules.retrieval.models import DocumentChunkEmbedding


def test_rrf_worked_example():
    fused = reciprocal_rank_fusion(["A", "B", "C"], ["C", "A", "D"])
    assert [item for item, _ in fused] == ["A", "C", "B", "D"]
    scores = dict(fused)
    assert RRF_K == 60
    assert scores["A"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["C"] == pytest.approx(1 / 63 + 1 / 61)
    assert scores["B"] == pytest.approx(1 / 62)
    assert scores["D"] == pytest.approx(1 / 63)


def test_rrf_handles_empty_lists():
    assert reciprocal_rank_fusion([], []) == []
    assert [i for i, _ in reciprocal_rank_fusion(["X", "Y"], [])] == ["X", "Y"]


def test_cosine_ranking_is_dot_product_of_unit_vectors_and_respects_allowed():
    chunk_vectors = np.array([[1, 0], [0.6, 0.8], [0, 1]], dtype=np.float32)
    query = np.array([0.8, 0.6], dtype=np.float32)
    ranking = cosine_ranking(query, chunk_vectors, [0, 1, 2])
    assert [position for position, _ in ranking] == [1, 0, 2]          # 0.96, 0.80, 0.60
    assert ranking[0][1] == pytest.approx(0.96)
    assert [position for position, _ in cosine_ranking(query, chunk_vectors, [0, 2])] == [0, 2]
    assert cosine_ranking(query, None, [0]) == []


class FakeEmbedder:
    """Deterministic 384-d unit vectors from a hash; counts how many texts it embedded."""

    def __init__(self):
        self.embedded = 0

    def embed_passages(self, texts):
        self.embedded += len(texts)
        out = []
        for text in texts:
            seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
            vector = np.random.default_rng(seed).standard_normal(embeddings.DIMENSIONS).astype(np.float32)
            out.append(vector / np.linalg.norm(vector))
        return np.vstack(out)


def _processed_document(client, monkeypatch):
    from backend.modules.documents.processors import pdf_processor
    from backend.tests.test_retrieval import make_student, upload_and_process
    from backend.tests.thesis_fixtures import VIVA

    monkeypatch.setattr(pdf_processor, "resolve_tesseract_cmd", lambda configured: None)
    headers = make_student(client)
    return headers, upload_and_process(client, headers, VIVA.pdf())


def test_vectors_are_stored_once_and_reused(client, monkeypatch):
    from backend.database.connection import SessionLocal

    _, document_id = _processed_document(client, monkeypatch)
    fake = FakeEmbedder()
    monkeypatch.setattr(embeddings, "get_embedder", lambda: fake)

    first = vectors.load_or_embed(document_id, [0, 1], ["alpha text", "beta text"])
    assert first.shape == (2, embeddings.DIMENSIONS) and fake.embedded == 2

    again = vectors.load_or_embed(document_id, [0, 1], ["alpha text", "beta text"])
    assert fake.embedded == 2                      # nothing re-embedded
    assert np.allclose(first, again)

    changed = vectors.load_or_embed(document_id, [0, 1], ["alpha text", "beta CHANGED"])
    assert fake.embedded == 3                      # only the changed chunk
    assert np.allclose(changed[0], first[0]) and not np.allclose(changed[1], first[1])

    with SessionLocal() as db:
        rows = db.query(DocumentChunkEmbedding).filter_by(document_id=document_id).all()
        assert len(rows) == 2 and all(len(row.vector) == embeddings.DIMENSIONS * 4 for row in rows)


def test_search_reports_hybrid_mode_and_vectors_go_with_the_document(client, monkeypatch):
    from backend.database.connection import SessionLocal
    from backend.modules.retrieval import cache

    fake = FakeEmbedder()
    fake.embed_query = lambda text: fake.embed_passages([text])[0]
    headers, document_id = _processed_document(client, monkeypatch)

    response = client.post(f"/api/v1/documents/{document_id}/search", headers=headers, json={"q": "sampling"})
    assert response.status_code == 200 and response.json()["mode"] == "bm25"     # switched off in tests

    monkeypatch.setattr(embeddings, "get_embedder", lambda: fake)
    cache.clear()
    response = client.post(f"/api/v1/documents/{document_id}/search", headers=headers, json={"q": "sampling"})
    body = response.json()
    assert response.status_code == 200 and body["mode"] == "hybrid" and body["results"]
    with SessionLocal() as db:
        assert db.query(DocumentChunkEmbedding).filter_by(document_id=document_id).count() > 0

    assert client.delete(f"/api/v1/documents/{document_id}", headers=headers).status_code in (200, 204)
    with SessionLocal() as db:
        assert db.query(DocumentChunkEmbedding).filter_by(document_id=document_id).count() == 0
    cache.clear()


def test_switched_off_means_bm25_only():
    # The suite runs with RETRIEVAL_EMBEDDINGS_ENABLED=false (conftest).
    with pytest.raises(embeddings.EmbeddingsUnavailable):
        embeddings.get_embedder()
    assert vectors.load_or_embed(1, [0], ["text"]) is None
