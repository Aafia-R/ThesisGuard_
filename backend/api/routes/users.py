from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.database.connection import get_db
from backend.services.user_service import (
    get_user_profile,
    update_user_profile
)
from backend.shared.schemas import ProfileResponse, ProfileUpdate
from backend.shared.security import get_current_user

router = APIRouter(prefix="/users", tags=["Users"])


@router.get("/me", response_model=ProfileResponse)
def read_my_profile(
    current_user = Depends(get_current_user)
):
    return get_user_profile(current_user)


@router.patch("/me", response_model=ProfileResponse)
def edit_my_profile(
    profile_data: ProfileUpdate,
    db: Session = Depends(get_db),
    current_user = Depends(get_current_user)
):
    return update_user_profile(db, current_user, profile_data)