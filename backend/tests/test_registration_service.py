
import pytest

from backend.database.connection import SessionLocal
from backend.repositories.user_repository import get_user_by_email
from backend.services.auth_service import register_user
from backend.shared.schemas import UserCreate
from backend.shared.exceptions import UserAlreadyExistsError


def test_register_user():
    db = SessionLocal()
    email = "registration_test@example.com"

    try:
        user_data = UserCreate(
            email=email,
            password="securepassword123"
        )

        user = register_user(db, user_data)

        assert user.id is not None
        assert user.email == email

    finally:
        existing = get_user_by_email(db, email)
        if existing:
            db.delete(existing)
            db.commit()
        db.close()


def test_duplicate_registration():
    db = SessionLocal()
    email = "duplicate_test@example.com"

    try:
        user_data = UserCreate(
            email=email,
            password="securepassword123"
        )

        register_user(db, user_data)

        with pytest.raises(UserAlreadyExistsError):
            register_user(db, user_data)

    finally:
        existing = get_user_by_email(db, email)
        if existing:
            db.delete(existing)
            db.commit()
        db.close()
