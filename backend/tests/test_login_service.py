
import pytest

from backend.database.connection import SessionLocal
from backend.repositories.user_repository import (
    create_user,
    get_user_by_email
)
from backend.services.auth_service import hash_password, login_user
from backend.shared.exceptions import InvalidCredentialsError
from backend.shared.schemas import LoginRequest
from backend.shared.security import verify_access_token


def create_test_user(db, email):
    password_hash = hash_password("securepassword123")
    return create_user(db, email, password_hash)


def cleanup_test_user(db, email):
    user = get_user_by_email(db, email)
    if user:
        db.delete(user)
        db.commit()


def test_login_success():
    db = SessionLocal()
    email = "login_success@example.com"

    try:
        create_test_user(db, email)

        login_data = LoginRequest(
            email=email,
            password="securepassword123"
        )

        result = login_user(db, login_data)

        assert result.token_type == "bearer"
        assert result.access_token

        payload = verify_access_token(result.access_token)
        user = get_user_by_email(db, email)

        assert payload["sub"] == str(user.id)

    finally:
        cleanup_test_user(db, email)
        db.close()


def test_login_wrong_password():
    db = SessionLocal()
    email = "login_wrong_password@example.com"

    try:
        create_test_user(db, email)

        login_data = LoginRequest(
            email=email,
            password="wrongpassword123"
        )

        with pytest.raises(InvalidCredentialsError):
            login_user(db, login_data)

    finally:
        cleanup_test_user(db, email)
        db.close()


def test_login_unknown_email():
    db = SessionLocal()

    login_data = LoginRequest(
        email="unknown_login@example.com",
        password="securepassword123"
    )

    try:
        with pytest.raises(InvalidCredentialsError):
            login_user(db, login_data)

    finally:
        db.close()


def test_unknown_email_still_runs_password_check(monkeypatch):
    """Prevents account discovery by timing: unknown emails cost a hash check too."""
    from backend.services import auth_service

    calls = []
    real_verify = auth_service.verify_password

    def spy(password, password_hash):
        calls.append(password_hash)
        return real_verify(password, password_hash)

    monkeypatch.setattr(auth_service, "verify_password", spy)

    db = SessionLocal()
    try:
        with pytest.raises(InvalidCredentialsError):
            login_user(db, LoginRequest(email="nobody_timing@example.com", password="whatever123"))
    finally:
        db.close()

    assert calls == [auth_service._DUMMY_PASSWORD_HASH]
