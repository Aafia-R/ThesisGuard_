
from backend.services.auth_service import hash_password, verify_password


def test_password_hashing():
    password = "mysecurepassword123"

    hashed = hash_password(password)

    assert hashed != password
    assert verify_password(password, hashed)


def test_wrong_password_fails():
    hashed = hash_password("correctpassword123")

    assert not verify_password("wrongpassword123", hashed)
