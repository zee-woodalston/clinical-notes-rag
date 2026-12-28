"""HTTP API: ``POST /v1/ask`` answers one question about one patient's notes."""

from __future__ import annotations

import hmac
import os
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from notesrag import __version__
from notesrag.config import ConfigError, Settings, load_settings
from notesrag.logging_utils import configure_logging
from notesrag.rag.service import NotesService, UnknownPatientError

API_KEY_ENV_VAR = "CNR_API_KEY"


class AskRequest(BaseModel):
    patient_id: str = Field(max_length=64, examples=["patient-3f9a1c20b7"])
    question: str = Field(min_length=3, max_length=500)


class CitationOut(BaseModel):
    note_id: str
    section: str
    note_date: str = Field(description="Shifted date; intervals between notes are preserved")
    quote: str


class AskResponse(BaseModel):
    request_id: str
    question: str = Field(description="The question after PHI was removed")
    answer: str
    abstained: bool
    reason: str
    confidence: float
    citations: list[CitationOut]


def create_app(settings: Settings | None = None, service: NotesService | None = None) -> FastAPI:
    settings = settings or load_settings()
    configure_logging(settings.log_level)
    api_key = os.environ.get(API_KEY_ENV_VAR, "")
    if settings.environment != "local" and not api_key:
        raise ConfigError(f"{API_KEY_ENV_VAR} must be set outside the local environment")
    notes = service or NotesService.from_artifacts(settings)
    app = FastAPI(title="Clinical notes question answering", version=__version__)

    def require_key(x_api_key: Annotated[str, Header()] = "") -> None:
        if api_key and not hmac.compare_digest(x_api_key.encode(), api_key.encode()):
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.post("/v1/ask", dependencies=[Depends(require_key)])
    def ask(body: AskRequest) -> AskResponse:
        try:
            result = notes.ask(body.patient_id, body.question)
        except UnknownPatientError:
            raise HTTPException(status_code=404, detail="Unknown patient") from None
        answer = result.answer
        return AskResponse(
            request_id=result.request_id,
            question=result.question,
            answer=answer.text,
            abstained=answer.abstained,
            reason=answer.reason,
            confidence=round(answer.confidence, 3),
            citations=[CitationOut(**vars(c)) for c in answer.citations],
        )

    return app
