"""
Owner-only adaptive viva endpoints (CP11):
  POST   /documents/{id}/viva/sessions                        start (first question chosen by Expectimax)
  GET    /documents/{id}/viva/sessions                        list
  GET    /documents/{id}/viva/sessions/{sid}                  state, current turn, history, mastery
  POST   /documents/{id}/viva/sessions/{sid}/answers          answer the current turn -> 202 (evaluation job)
  POST   /documents/{id}/viva/sessions/{sid}/end              end now
  GET    /documents/{id}/viva/sessions/{sid}/report           progress and (uncalibrated) readiness
  DELETE /documents/{id}/viva                                 delete every viva session
AI is off by default (503 AI_DISABLED for start and answers). Another user's document is a 404.
"""

from fastapi import APIRouter, Depends, Path, status
from sqlalchemy.orm import Session

from backend.database.connection import get_db
from backend.modules.documents.service import get_owned_document_with_pages
from backend.modules.thesis_analysis.service import get_analysis_service
from backend.modules.viva import service
from backend.modules.viva.schemas import (
    AnswerRequest, ReportView, SessionSummary, SessionView, StartRequest, VivaDeleted)
from backend.shared.security import get_current_user

router = APIRouter(prefix="/documents", tags=["Adaptive viva"])
MAX_ID = 2**63 - 1


@router.post("/{document_id}/viva/sessions", response_model=SessionView, status_code=status.HTTP_201_CREATED)
def start(body: StartRequest | None = None, document_id: int = Path(ge=1, le=MAX_ID), db: Session = Depends(get_db),
          current_user=Depends(get_current_user), ai_service=Depends(get_analysis_service)):
    document = get_owned_document_with_pages(db, document_id, current_user.id)
    session_id = service.start_session(db, document, (body or StartRequest()).max_turns, ai_service)
    view = service.session_view(db, document, session_id)
    _prefetch_question(view)
    return view


@router.get("/{document_id}/viva/sessions", response_model=list[SessionSummary])
def list_sessions(document_id: int = Path(ge=1, le=MAX_ID), db: Session = Depends(get_db),
                  current_user=Depends(get_current_user)):
    return service.list_sessions(db, get_owned_document_with_pages(db, document_id, current_user.id))


@router.get("/{document_id}/viva/sessions/{session_id}", response_model=SessionView)
def get_session(document_id: int = Path(ge=1, le=MAX_ID), session_id: int = Path(ge=1, le=MAX_ID),
                db: Session = Depends(get_db), current_user=Depends(get_current_user)):
    document = get_owned_document_with_pages(db, document_id, current_user.id)
    view = service.session_view(db, document, session_id)
    _prefetch_question(view)
    return view


def _prefetch_question(view) -> None:
    """Have the open question's audio synthesised in the background (voice on only), so playback starts sooner."""
    turn = view.current_turn
    if turn is not None and turn.evaluation_status == "awaiting_answer":
        from backend.voice.service import get_voice_service

        get_voice_service().prefetch(turn.prompt, examiner=turn.examiner)


@router.post("/{document_id}/viva/sessions/{session_id}/answers", response_model=SessionView,
             status_code=status.HTTP_202_ACCEPTED)
def answer(body: AnswerRequest, document_id: int = Path(ge=1, le=MAX_ID), session_id: int = Path(ge=1, le=MAX_ID),
           db: Session = Depends(get_db), current_user=Depends(get_current_user),
           ai_service=Depends(get_analysis_service)):
    document = get_owned_document_with_pages(db, document_id, current_user.id)
    service.answer(db, document, session_id, body.turn_id, body.answer, ai_service)
    db.expire_all()
    return service.session_view(db, document, session_id)


@router.post("/{document_id}/viva/sessions/{session_id}/end", response_model=SessionView)
def end(document_id: int = Path(ge=1, le=MAX_ID), session_id: int = Path(ge=1, le=MAX_ID),
        db: Session = Depends(get_db), current_user=Depends(get_current_user)):
    document = get_owned_document_with_pages(db, document_id, current_user.id)
    service.end_session(db, document, session_id)
    db.expire_all()
    return service.session_view(db, document, session_id)


@router.get("/{document_id}/viva/sessions/{session_id}/report", response_model=ReportView)
def get_report(document_id: int = Path(ge=1, le=MAX_ID), session_id: int = Path(ge=1, le=MAX_ID),
               db: Session = Depends(get_db), current_user=Depends(get_current_user)):
    document = get_owned_document_with_pages(db, document_id, current_user.id)
    return service.report_view(db, document, session_id)


@router.delete("/{document_id}/viva", response_model=VivaDeleted)
def delete_all(document_id: int = Path(ge=1, le=MAX_ID), db: Session = Depends(get_db),
               current_user=Depends(get_current_user)):
    document = get_owned_document_with_pages(db, document_id, current_user.id)
    return VivaDeleted(deleted_sessions=service.delete_all(document))
