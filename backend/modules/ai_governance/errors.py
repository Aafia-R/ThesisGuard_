"""Errors for consent management. They use the standard {"error": {...}} format."""

from datetime import date

from backend.shared.exceptions import AppException


class DestinationNotFoundError(AppException):
    def __init__(self):
        super().__init__("AI_DESTINATION_NOT_FOUND", "This AI destination does not exist.", 404)


class ConsentNotFoundError(AppException):
    def __init__(self):
        super().__init__("AI_CONSENT_NOT_FOUND", "This consent does not exist.", 404)


class TermsOutdatedError(AppException):
    def __init__(self):
        super().__init__(
            "AI_TERMS_OUTDATED",
            "The recorded privacy facts for this destination are outdated, so consent cannot be given.",
            409,
        )


class TermsChangedError(AppException):
    """You can only consent to the facts you were shown."""

    def __init__(self, current: date | None):
        super().__init__(
            "AI_TERMS_CHANGED",
            "The privacy facts for this destination have changed. Please review them again.",
            409,
            details={"current_terms_checked": current.isoformat() if current else None},
        )


class ConsentTextChangedError(AppException):
    def __init__(self, current: int):
        super().__init__(
            "AI_CONSENT_TEXT_CHANGED",
            "The consent wording has changed. Please review it again.",
            409,
            details={"current_text_version": current},
        )


class ConsentNotApplicableError(AppException):
    def __init__(self):
        super().__init__(
            "AI_CONSENT_NOT_APPLICABLE",
            "The current data policy does not allow this kind of data to be sent to this "
            "destination, so consent would have no effect.",
            409,
        )
