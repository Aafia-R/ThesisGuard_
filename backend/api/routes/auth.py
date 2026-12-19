
from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from backend.database.connection import get_db
from backend.services.auth_service import register_user
from backend.shared.schemas import UserCreate, UserResponse
from backend.services.auth_service import login_user
from backend.shared.schemas import LoginRequest, TokenResponse
from backend.shared.security import get_current_user
router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/register", response_model=UserResponse, status_code=201)
def register(
    user_data: UserCreate,
    db: Session = Depends(get_db)
):
    return register_user(db, user_data)

@router.post("/login", response_model=TokenResponse)
def login(
    login_data: LoginRequest,
    request: Request,
    db: Session = Depends(get_db)
):
    client = request.client.host if request.client else None
    return login_user(db, login_data, client=client)

@router.get("/me", response_model=UserResponse)
def get_me(
    current_user = Depends(get_current_user)
):
    return current_user