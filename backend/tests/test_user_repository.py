
from backend.database.connection import SessionLocal
from backend.repositories.user_repository import (
    get_user_by_email,
    create_user
)


def test_create_and_find_user():
    db = SessionLocal()

    try:
        email = "repository_test@example.com"

        # Remove an old test record if it exists
        existing = get_user_by_email(db, email)
        if existing:
            db.delete(existing)
            db.commit()

        user = create_user(
            db,
            email,
            "sample_password_hash"
        )

        assert user.id is not None
        assert user.email == email

        found_user = get_user_by_email(db, email)
        assert found_user is not None
        assert found_user.id == user.id

    finally:
        db.rollback()
        db.close()
