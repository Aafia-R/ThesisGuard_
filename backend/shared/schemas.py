from typing import Annotated

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    EmailStr,
    Field,
)


def _strip(value):
    return value.strip() if isinstance(value, str) else value


# An email address that is validated, trimmed and lowercased, so that
# "Student@Example.com " and "student@example.com" are the same account.
# Used for every incoming email: registration, login, and therefore also
# the duplicate-account check (which looks up the normalized value).
NormalizedEmail = Annotated[
    EmailStr,
    BeforeValidator(_strip),
    AfterValidator(str.lower),
]


class UserCreate(BaseModel):
    email: NormalizedEmail
    password: str = Field(min_length=8, max_length=128)


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: EmailStr


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: dict | list | None = None
    request_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


class LoginRequest(BaseModel):
    email: NormalizedEmail
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"

class ProfileResponse(BaseModel):
    id: int
    email: EmailStr
    display_name: str | None
    model_config = ConfigDict(from_attributes=True)


class ProfileUpdate(BaseModel):
    display_name: str = Field(min_length=1, max_length=100)