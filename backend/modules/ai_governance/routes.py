"""
/ai endpoints: what destinations exist and what they do with data, the
student's own consents, today's usage, and their own transmission history.

Every endpoint requires authentication and only ever touches the current
user's records. There is no admin endpoint. The user always comes from the
token, never from the request body.
"""

from fastapi import APIRouter, Depends, Query, Response
from sqlalchemy.orm import Session

from backend.config import settings
from backend.database.connection import get_db
from backend.modules.ai_governance import service
from backend.modules.ai_governance.consents import grant_consent, list_consents, revoke_consent
from backend.modules.ai_governance.schemas import (
    ConsentCreate,
    ConsentView,
    DestinationView,
    RevocationResponse,
    TransmissionPage,
    UsageView,
)
from backend.policy.consent import REVOCATION_NOTICE
from backend.policy.engine import PolicyEngine
from backend.shared.ai_catalog import AICatalog
from backend.shared.security import get_current_user

router = APIRouter(prefix="/ai", tags=["AI consent and usage"])

MAX_ID = 2**63 - 1


def get_catalog() -> AICatalog:
    return service.get_ai_catalog()


def get_policy(catalog: AICatalog = Depends(get_catalog)) -> PolicyEngine:
    # Used for the profile allow-lists and terms freshness only; consent
    # decisions for transmissions are made in the authorisation transaction.
    return PolicyEngine(catalog=catalog, profile=settings.data_policy_profile,
                        terms_max_age_days=settings.ai_terms_max_age_days)


@router.get("/destinations", response_model=list[DestinationView])
def destinations(db: Session = Depends(get_db), catalog: AICatalog = Depends(get_catalog),
                 policy: PolicyEngine = Depends(get_policy), current_user=Depends(get_current_user)):
    return service.list_destinations(db, catalog, policy, current_user.id, service.utcnow())


@router.get("/consents", response_model=list[ConsentView])
def my_consents(db: Session = Depends(get_db), catalog: AICatalog = Depends(get_catalog),
                current_user=Depends(get_current_user)):
    now = service.utcnow()
    return [service.consent_view(c, catalog, now) for c in list_consents(db, current_user.id)]


@router.post("/consents", response_model=ConsentView, status_code=201,
             responses={200: {"description": "An identical, still valid consent already exists"}})
def give_consent(body: ConsentCreate, response: Response, catalog: AICatalog = Depends(get_catalog),
                 policy: PolicyEngine = Depends(get_policy), current_user=Depends(get_current_user)):
    now = service.utcnow()
    consent, created = grant_consent(
        catalog=catalog, policy=policy, user_id=current_user.id, destination_key=body.destination,
        purpose=body.purpose, data_class=body.data_class,
        acknowledged_terms_checked=body.acknowledged_terms_checked,
        acknowledged_text_version=body.acknowledged_text_version,
        max_age_days=settings.ai_consent_max_age_days, now=now,
    )
    if not created:
        response.status_code = 200
    return service.consent_view(consent, catalog, now)


@router.delete("/consents/{consent_id}", response_model=RevocationResponse)
def withdraw_consent(consent_id: int, catalog: AICatalog = Depends(get_catalog),
                     current_user=Depends(get_current_user)):
    """200 (not 204) so the notice about already-sent data is always delivered."""
    now = service.utcnow()
    consent = revoke_consent(user_id=current_user.id, consent_id=consent_id, now=now)
    return RevocationResponse(consent=service.consent_view(consent, catalog, now), notice=REVOCATION_NOTICE)


@router.get("/usage", response_model=UsageView)
def my_usage(db: Session = Depends(get_db), catalog: AICatalog = Depends(get_catalog),
             current_user=Depends(get_current_user)):
    return service.usage_view(db, catalog, settings, current_user.id, service.utcnow())


@router.get("/transmissions", response_model=TransmissionPage)
def my_transmissions(limit: int = Query(default=20, ge=1, le=100),
                     before_id: int | None = Query(default=None, ge=1, le=MAX_ID),
                     db: Session = Depends(get_db), current_user=Depends(get_current_user)):
    return service.transmission_page(db, current_user.id, limit, before_id)
