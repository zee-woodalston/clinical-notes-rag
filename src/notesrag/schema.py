"""Records passed between pipeline steps, plus small JSONL helpers."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict

PhiLabel = Literal["NAME", "DATE", "PHONE", "EMAIL", "ID", "ADDRESS", "AGE"]
PHI_LABELS: tuple[PhiLabel, ...] = (
    "NAME",
    "DATE",
    "PHONE",
    "EMAIL",
    "ID",
    "ADDRESS",
    "AGE",
)


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Span(_Record):
    start: int
    end: int
    label: PhiLabel


class RawNote(_Record):
    """A note as it leaves the EHR, with gold PHI spans because it is synthetic."""

    note_id: str
    patient_id: str
    hospital: str
    note_type: str
    note_date: date
    text: str
    phi: tuple[Span, ...]


class SafeNote(_Record):
    """A de-identified note. IDs are keyed pseudonyms and the date is shifted."""

    note_id: str
    patient_id: str
    note_type: str
    note_date: date
    text: str


class Question(_Record):
    """An evaluation question. ``answer`` is None when the chart cannot answer it."""

    question_id: str
    patient_id: str
    topic: str
    style: Literal["direct", "paraphrase"]
    split: Literal["dev", "test"]
    text: str
    answer: str | None
    evidence: tuple[str, ...]


R = TypeVar("R", bound=BaseModel)


def write_jsonl(path: Path, records: Iterable[BaseModel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record.model_dump_json() + "\n")


def read_jsonl(path: Path, model: type[R]) -> list[R]:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run the earlier pipeline steps first")
    with path.open(encoding="utf-8") as handle:
        return [model.model_validate_json(line) for line in handle if line.strip()]
