"""
Owner-only viva question endpoints (CP10b):
  POST   /documents/{id}/questions                  draft candidates + CSP selection (202, background job)
  GET    /documents/{id}/questions/sets/{set_id}    set status, coverage, relaxations, notices
  GET    /documents/{id}/questions                  current selected questions (?include_candidates=true: all)
  POST   /documents/{id}/questions/reselect         re-run the CSP on stored candidates (no AI call)
  DELETE /documents/{id}/questions                  delete all question sets
AI is off by default (503 AI_DISABLED). Another user's document is a 404.
"""

from fastapi import APIRouter, Depends, Path, Query, status
from sqlalchemy.orm import Session

from backend.database.connection import get_db
from backend.modules.documents.service import get_owned_document_with_pages
from backend.modules.thesis_analysis.service import get_analysis_service
from backend.modules.viva_questions import service
from backend.modules.viva_questions.schemas import QuestionRequest, QuestionSetView, QuestionsDeleted, QuestionsView
from backend.shared.security import get_current_user

router = APIRouter(prefix="/documents", tags=["Viva questions"])
MAX_ID = 2**63 - 1


@router.post("/{document_id}/questions", response_model=QuestionSetView, status_code=status.HTTP_202_ACCEPTED)
def request_questions(body: QuestionRequest | None = None, document_id: int = Path(ge=1, le=MAX_ID),
                      db: Session = Depends(get_db), current_user=Depends(get_current_user),
                      ai_service=Depends(get_analysis_service)):
    document = get_owned_document_with_pages(db, document_id, current_user.id)
    body = body or QuestionRequest()
    set_id = service.start_questions(db, document, body.aspects, body.use_literature, ai_service)
    return service.set_view(db, document, set_id)


@router.get("/{document_id}/questions/sets/{set_id}", response_model=QuestionSetView)
def get_set(document_id: int = Path(ge=1, le=MAX_ID), set_id: int = Path(ge=1, le=MAX_ID),
            db: Session = Depends(get_db), current_user=Depends(get_current_user)):
    document = get_owned_document_with_pages(db, document_id, current_user.id)
    return service.set_view(db, document, set_id)


@router.get("/{document_id}/questions", response_model=QuestionsView)
def get_questions(document_id: int = Path(ge=1, le=MAX_ID), include_candidates: bool = Query(default=False),
                  db: Session = Depends(get_db), current_user=Depends(get_current_user)):
    document = get_owned_document_with_pages(db, document_id, current_user.id)
    return service.questions_view(db, document, include_candidates)


@router.post("/{document_id}/questions/reselect", response_model=QuestionsView)
def reselect(document_id: int = Path(ge=1, le=MAX_ID), db: Session = Depends(get_db),
             current_user=Depends(get_current_user)):
    document = get_owned_document_with_pages(db, document_id, current_user.id)
    return service.reselect(db, document)


@router.delete("/{document_id}/questions", response_model=QuestionsDeleted)
def delete_questions(document_id: int = Path(ge=1, le=MAX_ID), db: Session = Depends(get_db),
                     current_user=Depends(get_current_user)):
    document = get_owned_document_with_pages(db, document_id, current_user.id)
    return QuestionsDeleted(deleted_questions=service.delete_questions(document))
