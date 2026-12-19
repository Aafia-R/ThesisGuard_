
from datetime import datetime, timedelta, timezone

import jwt

from backend.config import settings
from fastapi import Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session

from backend.database.connection import get_db
from backend.repositories.user_repository import get_user_by_id
from backend.shared.exceptions import InvalidTokenError, NotAuthenticatedError

def create_access_token(user_id: int) -> str:
    """Create a signed JWT for an authenticated user."""

    expires_at = datetime.now(timezone.utc) + timedelta(
        minutes=settings.access_token_expire_minutes
    )

    payload = {
        "sub": str(user_id),
        "exp": expires_at
    }

    token = jwt.encode(
        payload,
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm
    )

    return token


def verify_access_token(token: str) -> dict:
    """Verify a JWT and return its payload."""

    payload = jwt.decode(
        token,
        settings.jwt_secret_key,
        algorithms=[settings.jwt_algorithm]
    )

    return payload

# auto_error=False: instead of FastAPI raising its own {"detail": ...} error
# when the header is missing or malformed, we receive None and raise ours.
bearer_scheme = HTTPBearer(auto_error=False)

def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db)
):
    # No "Authorization: Bearer <token>" header at all.
    if credentials is None:
        raise NotAuthenticatedError()

    # A token was sent, but it is forged, malformed, or expired.
    try:
        payload = verify_access_token(credentials.credentials)
        user_id = int(payload["sub"])
    except (jwt.InvalidTokenError, KeyError, ValueError):
        raise InvalidTokenError()

    user = get_user_by_id(db, user_id)

    # A valid token for an account that no longer exists.
    if not user:
        raise InvalidTokenError()

    return user