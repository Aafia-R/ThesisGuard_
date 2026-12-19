
import pytest
from pydantic import ValidationError

from backend.shared.schemas import UserCreate


def test_valid_user_data():
    user = UserCreate(
        email="student@example.com",
        password="mypassword123"
    )

    assert user.email == "student@example.com"


def test_invalid_email():
    with pytest.raises(ValidationError):
        UserCreate(
            email="not-an-email",
            password="mypassword123"
        )


def test_short_password():
    with pytest.raises(ValidationError):
        UserCreate(
            email="student@example.com",
            password="123"
        )
