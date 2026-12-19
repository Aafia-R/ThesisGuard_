"""
Owner-only thesis analysis endpoints:
  POST   /documents/{id}/analysis              enqueue an analysis (202)
  GET    /documents/{id}/analysis/jobs/{job}   job status
  GET    /documents/{id}/analysis              current analysis with evidence
  DELETE /documents/{id}/analysis              delete all analysis content

AI is off by default: POST returns 503 AI_DISABLED until it is enabled and
configured. Another user's document is a 404.
"""

from fastapi import APIRouter, Depends, Path, status
from sqlalchemy.orm import Session

from backend.database.connection import get_db
from backend.modules.documents.service import get_owned_document_with_pages
from backend.modules.thesis_analysis import service
from backend.modules.thesis_analysis.schemas import AnalysisDeleted, AnalysisRequest, AnalysisView, JobView
from backend.shared.security import get_current_user

router = APIRouter(prefix="/documents", tags=["Thesis analysis"])
MAX_ID = 2**63 - 1


@router.post("/{document_id}/analysis", response_model=JobView, status_code=status.HTTP_202_ACCEPTED)
def request_analysis(
    body: AnalysisRequest | None = None,
    document_id: int = Path(ge=1, le=MAX_ID),
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user),
    ai_service=Depends(service.get_analysis_service),
):
    document = get_owned_document_with_pages(db, document_id, current_user.id)
    job = service.start_analysis(db, document, body.aspects if body else None, ai_service)
    return service.job_view(db, document, job.id)


@router.get("/{document_id}/analysis/jobs/{job_id}", response_model=JobView)
def get_job(
    document_id: int = Path(ge=1, le=MAX_ID),
    job_id: int = Path(ge=1, le=MAX_ID),
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user),
):
    document = get_owned_document_with_pages(db, document_id, current_user.id)
    return service.job_view(db, document, job_id)


@router.get("/{document_id}/analysis", response_model=AnalysisView)
def get_analysis(
    document_id: int = Path(ge=1, le=MAX_ID),
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user),
):
    document = get_owned_document_with_pages(db, document_id, current_user.id)
    return service.analysis_view(db, document)


@router.delete("/{document_id}/analysis", response_model=AnalysisDeleted)
def delete_analysis(
    document_id: int = Path(ge=1, le=MAX_ID),
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user),
):
    document = get_owned_document_with_pages(db, document_id, current_user.id)
    return AnalysisDeleted(deleted_items=service.delete_analysis(document))
