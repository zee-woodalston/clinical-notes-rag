"""The question-answering path shared by the CLI and the API.

Every request goes through the same steps: redact the question, search one patient's
notes, answer with a citation or abstain, and write an audit record without any text.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib

from notesrag.config import Settings
from notesrag.deid.redact import Deidentifier, pseudonym
from notesrag.rag.answer import Answer, Answerer, ClaudeAnswerer, ExtractiveAnswerer
from notesrag.rag.index import NoteIndex

logger = logging.getLogger(__name__)

_CAPITALIZED = re.compile(r"(?<=[a-z,;] )[A-Z][a-z]+\b")


class UnknownPatientError(KeyError):
    """No indexed notes exist for the requested patient."""


def redact_question(question: str, deidentifier: Deidentifier, index: NoteIndex) -> str:
    """Remove PHI from a question.

    Questions are short, so the tagger has little context to work with. As a second net,
    a capitalized word in mid-sentence that never occurs in the notes is taken for a name.
    """
    redacted = deidentifier.redact(question)
    return _CAPITALIZED.sub(
        lambda match: match.group() if index.knows(match.group()) else "[NAME]", redacted
    )


@dataclass(frozen=True)
class Response:
    request_id: str
    question: str  # as redacted, which is what the search and any LLM saw
    answer: Answer


class NotesService:
    def __init__(
        self, settings: Settings, index: NoteIndex, deidentifier: Deidentifier, answerer: Answerer
    ) -> None:
        self.settings = settings
        self.index = index
        self.deidentifier = deidentifier
        self.answerer = answerer

    @classmethod
    def from_artifacts(cls, settings: Settings, client: Any | None = None) -> NotesService:
        paths = settings.paths
        index = NoteIndex.load(paths.index)
        if not paths.deid_model.is_file():
            raise FileNotFoundError(f"{paths.deid_model} not found; run `cnrag deid` first")
        deidentifier = joblib.load(paths.deid_model)["deidentifier"]
        answerer: Answerer
        if settings.answer.provider == "claude":
            answerer = ClaudeAnswerer(settings.answer, client)
        else:
            answerer = ExtractiveAnswerer(index, settings.answer.min_confidence)
        return cls(settings, index, deidentifier, answerer)

    def ask(self, patient_id: str, question: str) -> Response:
        if not self.index.has_patient(patient_id):
            raise UnknownPatientError(patient_id)
        safe_question = redact_question(question, self.deidentifier, self.index)
        chunks = self.index.search(safe_question, patient_id)
        response = Response(
            request_id=uuid.uuid4().hex[:12],
            question=safe_question,
            answer=self.answerer.answer(safe_question, chunks),
        )
        self._audit(patient_id, response)
        return response

    def _audit(self, patient_id: str, response: Response) -> None:
        """Who was asked about, which notes were shown, and the outcome. Never the text."""
        secret = self.settings.deid.secret.get_secret_value()
        record = {
            "ts": datetime.now(tz=UTC).isoformat(timespec="seconds"),
            "request_id": response.request_id,
            "patient_id": patient_id,
            "question_hash": pseudonym(secret, "question", response.question),
            "provider": self.settings.answer.provider,
            "outcome": response.answer.reason,
            "cited_notes": sorted({c.note_id for c in response.answer.citations}),
        }
        path: Path = self.settings.paths.audit_log
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
