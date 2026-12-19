
from uuid import uuid4

from backend.database.connection import SessionLocal
from backend.models.user import User


def test_student_can_view_and_update_profile(client):
    email = f"profile_{uuid4().hex}@example.com"
    password = "securepassword123"

    try:
        registration = client.post(
            "/api/v1/auth/register",
            json={"email": email, "password": password}
        )
        assert registration.status_code == 201

        login = client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": password}
        )
        assert login.status_code == 200

        token = login.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        # View the initial profile.
        response = client.get(
            "/api/v1/users/me",
            headers=headers
        )
        assert response.status_code == 200
        assert response.json()["email"] == email
        assert response.json()["display_name"] is None

        # Update the display name.
        response = client.patch(
            "/api/v1/users/me",
            headers=headers,
            json={"display_name": "Test Student"}
        )
        assert response.status_code == 200
        assert response.json()["display_name"] == "Test Student"

    finally:
        db = SessionLocal()
        try:
            user = db.query(User).filter(User.email == email).first()
            if user:
                db.delete(user)
                db.commit()
        finally:
            db.close()


def test_profile_requires_authentication(client):
    response = client.get("/api/v1/users/me")
    assert response.status_code == 401
