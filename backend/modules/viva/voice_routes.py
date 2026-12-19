"""
Voice endpoints (CP13): a thin, local input/output layer around the viva.

  GET  /voice/status
       Is voice on, and is each local engine installed and configured?
  GET  /documents/{id}/viva/sessions/{sid}/turns/{tid}/speech
       The turn's EXACT stored prompt, spoken in its examiner's voice
       (audio/wav). There is no way to send text to be spoken.
  POST /documents/{id}/viva/sessions/{sid}/turns/{tid}/transcribe
       Body: the raw recording (Content-Type audio/webm, audio/ogg,
       audio/mp4, ...), read IN MEMORY up to the size limit (no multipart,
       so no temporary upload file). Returns text for the student to REVIEW
       AND EDIT; nothing is submitted: the answer still goes through
       POST .../answers (the only evaluation path).
Order of checks: authentication, ownership (another student's thesis or
session is a 404), the turn's state, then voice availability and limits.
Nothing here logs content.
"""

import logging

from fastapi import APIRouter, Depends, Path, Request, Response
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database.connection import get_db
from backend.modules.documents.service import get_owned_document_with_pages
from backend.modules.viva import repository
from backend.modules.viva.models import VivaTurn
from backend.modules.viva.service import _owned
from backend.shared.exceptions import AppException
from backend.shared.security import get_current_user
from backend.voice.interfaces import AudioTooLargeError
from backend.voice.service import VoiceService, get_voice_service

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Voice"])
MAX_ID = 2**63 - 1


class EngineStatus(BaseModel):
    available: bool
    reason: str | None


class VoiceStatus(BaseModel):
    enabled: bool
    speech: EngineStatus
    transcription: EngineStatus
    language: str
    max_seconds: int
    max_bytes: int
    accepted_types: list[str]
    local_only: bool


class TranscriptView(BaseModel):
    text: str
    duration_seconds: float
    language: str
    review_required: bool = True
    notice: str = ("This is an automatic transcript. Check and correct it before you submit: your answer is "
                   "assessed exactly as submitted.")


@router.get("/voice/status", response_model=VoiceStatus)
def voice_status(current_user=Depends(get_current_user), voice: VoiceService = Depends(get_voice_service)):
    return voice.status()


def _turn(db: Session, document_id: int, session_id: int, turn_id: int, user_id: int) -> tuple:
    document = get_owned_document_with_pages(db, document_id, user_id)
    viva = _owned(db, document, session_id)
    turn = db.scalar(select(VivaTurn).where(VivaTurn.id == turn_id, VivaTurn.session_id == viva.id))
    if turn is None:
        raise AppException("VIVA_TURN_NOT_FOUND", "This question is not part of this session.", 404)
    return viva, turn


@router.get("/documents/{document_id}/viva/sessions/{session_id}/turns/{turn_id}/speech",
            responses={200: {"content": {"audio/wav": {}}}}, response_class=Response)
def speak_turn(document_id: int = Path(ge=1, le=MAX_ID), session_id: int = Path(ge=1, le=MAX_ID),
               turn_id: int = Path(ge=1, le=MAX_ID), db: Session = Depends(get_db),
               current_user=Depends(get_current_user), voice: VoiceService = Depends(get_voice_service)):
    _viva, turn = _turn(db, document_id, session_id, turn_id, current_user.id)
    prompt, examiner = turn.prompt_text, turn.examiner          # read from the database, never from the client
    db.close()                                                  # do not hold a connection during synthesis
    audio = voice.speak(prompt, examiner=examiner)
    logger.info("Voice: spoke turn %s as %s (%s bytes).", turn_id, voice.voice_for(examiner), len(audio.data))
    return Response(content=audio.data, media_type=audio.mime,
                    headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


async def _read_limited(request: Request, limit: int) -> bytes:
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit:
        raise AudioTooLargeError()
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise AudioTooLargeError()
        chunks.append(chunk)
    return b"".join(chunks)


@router.post("/documents/{document_id}/viva/sessions/{session_id}/turns/{turn_id}/transcribe",
             response_model=TranscriptView,
             openapi_extra={"requestBody": {"required": True, "content": {t: {"schema": {"type": "string", "format": "binary"}}
                                                                         for t in ("audio/webm", "audio/ogg", "audio/mp4")}}})
async def transcribe_answer(request: Request, document_id: int = Path(ge=1, le=MAX_ID),
                            session_id: int = Path(ge=1, le=MAX_ID), turn_id: int = Path(ge=1, le=MAX_ID),
                            db: Session = Depends(get_db), current_user=Depends(get_current_user),
                            voice: VoiceService = Depends(get_voice_service)):
    viva, turn = _turn(db, document_id, session_id, turn_id, current_user.id)
    last = repository.turns_of(db, viva.id)[-1]
    if viva.status != "active" or last.id != turn.id or turn.evaluation_status not in ("awaiting_answer", "failed"):
        raise AppException("VIVA_TURN_NOT_OPEN", "This question is not waiting for an answer.", 409)
    hints = (turn.prompt_text,)                                 # the question itself: local engines only
    db.close()
    voice.require_transcription()                                # off / not installed: refuse before reading
    voice.check_upload(request.headers.get("content-type"), 1)   # unsupported type: refuse before reading
    audio = await _read_limited(request, voice.max_bytes)
    from starlette.concurrency import run_in_threadpool
    transcript = await run_in_threadpool(voice.transcribe, audio, request.headers.get("content-type", ""), hints=hints)
    del audio                                                   # the recording is never kept
    logger.info("Voice: transcribed an answer for turn %s (%.1f s, %s characters).", turn_id,
                transcript.duration_seconds, len(transcript.text))
    return TranscriptView(text=transcript.text, duration_seconds=transcript.duration_seconds, language="en")
