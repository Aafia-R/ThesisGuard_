
class AppException(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 400,
        details: dict | list | None = None,
        headers: dict[str, str] | None = None
    ):
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details
        # Optional HTTP response headers, e.g. WWW-Authenticate on 401.
        self.headers = headers

        super().__init__(message)


class UserAlreadyExistsError(AppException):
    def __init__(self):
        super().__init__(
            code="USER_ALREADY_EXISTS",
            message="An account with this email already exists.",
            status_code=409
        )


class UserNotFoundError(AppException):
    def __init__(self):
        super().__init__(
            code="USER_NOT_FOUND",
            message="The requested user was not found.",
            status_code=404
        )


# The standard HTTP header telling a client that it must send a Bearer token.
BEARER_CHALLENGE = {"WWW-Authenticate": "Bearer"}


class InvalidCredentialsError(AppException):
    """Login failed: wrong email or password."""

    def __init__(self):
        super().__init__(
            code="INVALID_CREDENTIALS",
            message="Incorrect email or password.",
            status_code=401
        )


class NotAuthenticatedError(AppException):
    """A protected endpoint was called without a usable Bearer token."""

    def __init__(self):
        super().__init__(
            code="NOT_AUTHENTICATED",
            message="Authentication is required. Please log in.",
            status_code=401,
            headers=BEARER_CHALLENGE
        )


class InvalidTokenError(AppException):
    """A token was sent but is invalid, expired, or belongs to no user."""

    def __init__(self):
        super().__init__(
            code="INVALID_TOKEN",
            message="Your session is invalid or has expired. Please log in again.",
            status_code=401,
            headers=BEARER_CHALLENGE
        )
