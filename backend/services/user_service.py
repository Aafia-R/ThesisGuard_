from sqlalchemy.orm import Session

from backend.models.user import User
from backend.shared.schemas import ProfileResponse, ProfileUpdate


def get_user_profile(user: User) -> ProfileResponse:
    return ProfileResponse.model_validate(user)


def update_user_profile(
    db: Session,
    user: User,
    profile_data: ProfileUpdate
) -> ProfileResponse:
    user.display_name = profile_data.display_name

    db.commit()
    db.refresh(user)

    return ProfileResponse.model_validate(user)