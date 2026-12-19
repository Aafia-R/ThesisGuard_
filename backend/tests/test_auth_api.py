"""
Authentication errors must clearly distinguish:
  - no credentials sent           -> 401 NOT_AUTHENTICATED
  - invalid / expired token       -> 401 INVALID_TOKEN
  - wrong email or password       -> 401 INVALID_CREDENTIALS
and email addresses must be case-insensitive everywhere.
"""

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import jwt

from backend.config import settings
from backend.database.connection import SessionLocal
from backend.models.user import User

PASSWORD = "securepassword123"


def register(client, email):
    return client.post(
        "/api/v1/auth/register", json={"email": email, "password": PASSWORD}
    )


def login(client, email, password=PASSWORD):
    return client.post(
        "/api/v1/auth/login", json={"email": email, "password": password}
    )


def unique_email(prefix="Student"):
    return f"{prefix}_{uuid4().hex[:8]}@Example.COM"


def test_missing_or_malformed_credentials_are_not_authenticated(client):
    for headers in [{}, {"Authorization": "Token abc"}, {"Authorization": "Bearer"}]:
        response = client.get("/api/v1/auth/me", headers=headers)

        assert response.status_code == 401
        assert response.json()["error"]["code"] == "NOT_AUTHENTICATED"
        assert response.headers["www-authenticate"] == "Bearer"


def test_bad_expired_or_orphaned_tokens_are_invalid(client):
    email = unique_email()
    register(client, email)
    user_token = login(client, email).json()["access_token"]

    expired_token = jwt.encode(
        {"sub": "1", "exp": datetime.now(timezone.utc) - timedelta(minutes=1)},
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )

    # Delete the user: their still-unexpired token must stop working.
    db = SessionLocal()
    try:
        db.delete(db.query(User).filter(User.email == email.lower()).one())
        db.commit()
    finally:
        db.close()

    for token in ["not-a-jwt", expired_token, user_token]:
        response = client.get(
            "/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"}
        )

        assert response.status_code == 401
        assert response.json()["error"]["code"] == "INVALID_TOKEN"
        assert response.headers["www-authenticate"] == "Bearer"


def test_wrong_login_is_invalid_credentials(client):
    email = unique_email()
    register(client, email)

    for response in [login(client, email, "wrongpassword1"), login(client, unique_email("nobody"))]:
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "INVALID_CREDENTIALS"


def test_email_is_case_insensitive_everywhere(client):
    email = unique_email()

    registered = register(client, f"  {email}  ")
    assert registered.status_code == 201
    assert registered.json()["email"] == email.lower()

    # The same address in different case is a duplicate, not a new account.
    duplicate = register(client, email.upper())
    assert duplicate.status_code == 409
    assert duplicate.json()["error"]["code"] == "USER_ALREADY_EXISTS"

    # Login works with any capitalisation.
    assert login(client, email.upper()).status_code == 200
    assert login(client, email.lower()).status_code == 200
