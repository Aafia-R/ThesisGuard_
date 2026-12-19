
from backend.shared.exceptions import (
    AppException,
    UserAlreadyExistsError,
    UserNotFoundError,
)


def test_user_already_exists_error():
    error = UserAlreadyExistsError()

    assert error.code == "USER_ALREADY_EXISTS"
    assert error.status_code == 409


def test_user_not_found_error():
    error = UserNotFoundError()

    assert error.code == "USER_NOT_FOUND"
    assert error.status_code == 404


def test_custom_app_exception():
    error = AppException(
        code="TEST_ERROR",
        message="Something went wrong.",
        status_code=400
    )

    assert error.message == "Something went wrong."
