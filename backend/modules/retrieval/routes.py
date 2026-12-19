"""
Owner-only retrieval endpoints for one document:
  GET  /documents/{id}/search?q=&k=&kinds=   hybrid (BM25 + local embeddings) search in YOUR thesis
  GET  /documents/{id}/index                 status of its search index
  POST /documents/{id}/index                 rebuild it from the stored pages/sections

Another user's document is a 404, exactly like every other document endpoint.
"""

from fastapi import APIRouter, Depends, Path
from sqlalchemy.orm import Session

from backend.database.connection import get_db
from backend.modules.documents.service import get_owned_document_with_pages
from backend.modules.retrieval import service
from backend.modules.retrieval.chunking import KINDS
from backend.modules.retrieval.schemas import IndexStatusResponse, SearchRequest, SearchResponse
from backend.shared.exceptions import AppException
from backend.shared.security import get_current_user

router = APIRouter(prefix="/documents", tags=["Search"])
MAX_ID = 2**63 - 1


@router.post("/{document_id}/search", response_model=SearchResponse)
def search_document(
    body: SearchRequest,
    document_id: int = Path(ge=1, le=MAX_ID),
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user),
):
    """POST, with the query in the body: search words never appear in a URL (see SearchRequest)."""
    if body.kinds and any(kind not in KINDS for kind in body.kinds):
        raise AppException("VALIDATION_ERROR", f"kinds must be among {list(KINDS)}.", 422)
    document = get_owned_document_with_pages(db, document_id, current_user.id)
    return service.search(db, document, body.q, body.k, tuple(body.kinds) if body.kinds else None)


@router.get("/{document_id}/index", response_model=IndexStatusResponse)
def get_index_status(
    document_id: int = Path(ge=1, le=MAX_ID),
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user),
):
    document = get_owned_document_with_pages(db, document_id, current_user.id)
    return service.index_status(db, document)


@router.post("/{document_id}/index", response_model=IndexStatusResponse)
def rebuild_document_index(
    document_id: int = Path(ge=1, le=MAX_ID),
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user),
):
    get_owned_document_with_pages(db, document_id, current_user.id)
    service.rebuild_index(document_id, current_user.id)
    db.expire_all()
    return service.index_status(db, get_owned_document_with_pages(db, document_id, current_user.id))
