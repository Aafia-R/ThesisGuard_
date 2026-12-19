"""
Owner-only literature endpoints (CP10a):
  POST   /documents/{id}/literature/plan                     proposed queries + disclosure warning (no network)
  POST   /documents/{id}/literature/searches                 approve EXACT queries -> 202 (background job)
  GET    /documents/{id}/literature/searches/{search_id}     search status
  GET    /documents/{id}/literature                          works with provenance (abstract excerpt only)
  DELETE /documents/{id}/literature                          delete all literature of the document
Search is OFF by default (503 LITERATURE_SEARCH_DISABLED). Another user's document is a 404.
"""

from fastapi import APIRouter, Depends, Path, status
from sqlalchemy.orm import Session

from backend.database.connection import get_db
from backend.modules.documents.service import get_owned_document_with_pages
from backend.modules.literature import service
from backend.modules.literature.schemas import LiteratureDeleted, LiteratureView, SearchPlan, SearchRequest, SearchView
from backend.shared.security import get_current_user

router = APIRouter(prefix="/documents", tags=["Literature"])
MAX_ID = 2**63 - 1


@router.post("/{document_id}/literature/plan", response_model=SearchPlan)
def plan_search(document_id: int = Path(ge=1, le=MAX_ID), db: Session = Depends(get_db),
                current_user=Depends(get_current_user)):
    return service.plan(db, get_owned_document_with_pages(db, document_id, current_user.id))


@router.post("/{document_id}/literature/searches", response_model=SearchView, status_code=status.HTTP_202_ACCEPTED)
def approve_search(body: SearchRequest, document_id: int = Path(ge=1, le=MAX_ID), db: Session = Depends(get_db),
                   current_user=Depends(get_current_user)):
    document = get_owned_document_with_pages(db, document_id, current_user.id)
    search_id = service.start_search(db, document, body.queries, body.sources)
    return service.search_view(db, document, search_id)


@router.get("/{document_id}/literature/searches/{search_id}", response_model=SearchView)
def get_search(document_id: int = Path(ge=1, le=MAX_ID), search_id: int = Path(ge=1, le=MAX_ID),
               db: Session = Depends(get_db), current_user=Depends(get_current_user)):
    return service.search_view(db, get_owned_document_with_pages(db, document_id, current_user.id), search_id)


@router.get("/{document_id}/literature", response_model=LiteratureView)
def get_literature(document_id: int = Path(ge=1, le=MAX_ID), db: Session = Depends(get_db),
                   current_user=Depends(get_current_user)):
    return service.literature_view(db, get_owned_document_with_pages(db, document_id, current_user.id))


@router.delete("/{document_id}/literature", response_model=LiteratureDeleted)
def delete_literature(document_id: int = Path(ge=1, le=MAX_ID), db: Session = Depends(get_db),
                      current_user=Depends(get_current_user)):
    document = get_owned_document_with_pages(db, document_id, current_user.id)
    return LiteratureDeleted(works_deleted=service.delete_literature(document))
