
from uuid import uuid4

from backend.database.connection import SessionLocal
from backend.models.user import User


def test_authenticated_user_can_access_me(client):
    email = f"auth_test_{uuid4().hex}@example.com"

    try:
        # Register a test account.
        registration = client.post(
            "/api/v1/auth/register",
            json={
                "email": email,
                "password": "securepassword123"
            }
        )
        assert registration.status_code == 201

        # Log in and obtain a JWT.
        login = client.post(
            "/api/v1/auth/login",
            json={
                "email": email,
                "password": "securepassword123"
            }
        )
        assert login.status_code == 200

        token = login.json()["access_token"]

        # Access the protected endpoint.
        response = client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {token}"}
        )

        assert response.status_code == 200
        assert response.json()["email"] == email

    finally:
        db = SessionLocal()
        try:
            user = db.query(User).filter(User.email == email).first()
            if user:
                db.delete(user)
                db.commit()
        finally:
            db.close()


def test_unauthenticated_user_cannot_access_me(client):
    response = client.get("/api/v1/auth/me")

    assert response.status_code == 401
