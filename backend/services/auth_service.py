
from pwdlib import PasswordHash
from sqlalchemy.orm import Session
from backend.shared.exceptions import InvalidCredentialsError
from backend.shared.schemas import LoginRequest, TokenResponse
from backend.shared.security import create_access_token
from backend.shared import login_throttle
from backend.repositories.user_repository import (
    get_user_by_email,
    create_user
)
from backend.shared.exceptions import UserAlreadyExistsError
from backend.shared.schemas import UserCreate, UserResponse

password_hasher = PasswordHash.recommended()

# A hash of a random throwaway password, created once at startup. When a
# login uses an unknown email we still verify against this hash, so the
# response takes as long as a real wrong-password check. Otherwise attackers
# could discover which emails have accounts by timing the responses.
_DUMMY_PASSWORD_HASH = password_hasher.hash("thesisguard-timing-equaliser")


def hash_password(password: str) -> str:
    """Convert a plain password into a secure password hash."""
    return password_hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    """Check whether a password matches its stored hash."""
    return password_hasher.verify(password, password_hash)

def register_user(db: Session, user_data: UserCreate) -> UserResponse:
    existing_user = get_user_by_email(db, user_data.email)

    if existing_user:
        raise UserAlreadyExistsError()

    hashed_password = hash_password(user_data.password)

    new_user = create_user(
        db,
        user_data.email,
        hashed_password
    )

    return UserResponse.model_validate(new_user)

def login_user(db: Session, login_data: LoginRequest, client: str | None = None) -> TokenResponse:
    # Too many recent failures for this email or client address: refuse (429)
    # before checking the password, so guessing cannot continue.
    login_throttle.check_allowed(login_data.email, client)

    user = get_user_by_email(db, login_data.email)

    if not user:
        verify_password(login_data.password, _DUMMY_PASSWORD_HASH)
        login_throttle.record_failure(login_data.email, client)
        raise InvalidCredentialsError()

    password_is_valid = verify_password(
        login_data.password,
        user.password_hash
    )

    if not password_is_valid:
        login_throttle.record_failure(login_data.email, client)
        raise InvalidCredentialsError()

    login_throttle.record_success(login_data.email)

    token = create_access_token(user.id)

    return TokenResponse(
        access_token=token,
        token_type="bearer"
    )