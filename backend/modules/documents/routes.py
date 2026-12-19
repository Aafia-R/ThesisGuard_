from pathlib import Path as FilePath

from fastapi import APIRouter, Depends, File, Path, Response, UploadFile
from sqlalchemy.orm import Session

from backend.database.connection import get_db
from backend.modules.documents.processing_service import process_user_document
from backend.modules.documents.schemas import (
    AvailabilityResponse,
    AvailabilityUpdate,
    DocumentContentResponse,
    DocumentDetailResponse,
    DocumentResponse,
    PageDetailResponse,
    PageResponse,
    SectionDetailResponse,
    SectionResponse,
)
from backend.modules.documents.service import (
    delete_user_document,
    get_document_content,
    get_document_page,
    get_owned_document_with_pages,
    get_user_document,
    list_document_pages,
    list_user_documents,
    set_availability_declaration,
    upload_thesis,
)
from backend.modules.documents.structure_service import (
    list_sections,
    redetect_structure,
    section_detail,
)
from backend.shared.exceptions import AppException
from backend.shared.security import get_current_user

# The fictional sample thesis (docs/sample_thesis), used by "Try the sample thesis".
SAMPLE_THESIS = FilePath(__file__).resolve().parents[3] / "docs" / "sample_thesis" / "sample_thesis.pdf"


router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post("/upload", response_model=DocumentResponse, status_code=201)
def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user)
):
    return upload_thesis(db, current_user.id, file)


@router.post("/sample", response_model=DocumentResponse, status_code=201)
def upload_sample_document(
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user)
):
    """Adds the fictional sample thesis to the user's documents (works with the keyless demo)."""
    if not SAMPLE_THESIS.is_file():
        raise AppException(code="SAMPLE_NOT_AVAILABLE",
                           message="The sample thesis is not available on this server.", status_code=404)
    with SAMPLE_THESIS.open("rb") as handle:
        return upload_thesis(db, current_user.id, UploadFile(file=handle, filename="sample_thesis.pdf"))


@router.get("/", response_model=list[DocumentResponse])
def list_documents(
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user)
):
    return list_user_documents(db, current_user.id)


@router.post("/{document_id}/process", response_model=DocumentDetailResponse)
def process_document(
    document_id: int,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user)
):
    return process_user_document(
        db=db,
        document_id=document_id,
        user_id=current_user.id
    )


@router.get("/{document_id}", response_model=DocumentDetailResponse)
def get_document(
    document_id: int,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user)
):
    return get_user_document(db, document_id, current_user.id)


@router.delete("/{document_id}", status_code=204)
def delete_document_endpoint(
    document_id: int,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user)
):
    delete_user_document(db=db, document_id=document_id, user_id=current_user.id)
    return Response(status_code=204)


@router.get("/{document_id}/content", response_model=DocumentContentResponse)
def get_document_content_endpoint(
    document_id: int,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user)
):
    return get_document_content(db=db, document_id=document_id, user_id=current_user.id)


@router.get("/{document_id}/pages", response_model=list[PageResponse])
def list_pages(
    document_id: int,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user)
):
    return list_document_pages(db, document_id, current_user.id)


@router.get("/{document_id}/pages/{page_number}", response_model=PageDetailResponse)
def get_page(
    document_id: int,
    page_number: int = Path(ge=1),
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user)
):
    return get_document_page(db, document_id, current_user.id, page_number)


@router.get("/{document_id}/sections", response_model=list[SectionResponse])
def list_document_sections(
    document_id: int,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user)
):
    document = get_owned_document_with_pages(db, document_id, current_user.id)
    return list_sections(db, document)


@router.get("/{document_id}/sections/{section_id}", response_model=SectionDetailResponse)
def get_document_section(
    document_id: int,
    section_id: int,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user)
):
    document = get_owned_document_with_pages(db, document_id, current_user.id)
    return section_detail(db, document, section_id)


@router.post("/{document_id}/structure", response_model=list[SectionResponse])
def redetect_document_structure(
    document_id: int,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user)
):
    """Re-run structure detection without repeating OCR; replaces sections only."""
    document = get_owned_document_with_pages(db, document_id, current_user.id)
    return redetect_structure(db, document)


@router.patch("/{document_id}/availability", response_model=AvailabilityResponse)
def update_availability(
    document_id: int,
    body: AvailabilityUpdate,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user)
):
    """
    Record whether the student declares the thesis published. Informational
    only: the effective data class stays "confidential".
    """
    return set_availability_declaration(db, document_id, current_user.id, body.declaration)
