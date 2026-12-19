
import jwt
import pytest

from backend.config import settings
from backend.shared.security import (
    create_access_token,
    verify_access_token
)


def test_create_and_verify_token():
    token = create_access_token(user_id=5)

    payload = verify_access_token(token)

    assert payload["sub"] == "5"
    assert "exp" in payload


def test_invalid_token_is_rejected():
    with pytest.raises(jwt.InvalidTokenError):
        verify_access_token("this-is-not-a-valid-token")


def test_token_signed_with_wrong_secret_is_rejected():
    token = jwt.encode(
        {"sub": "5"},
        "incorrect-secret",
        algorithm=settings.jwt_algorithm
    )

    with pytest.raises(jwt.InvalidTokenError):
        verify_access_token(token)
