"""Turn detected PHI into safe text.

Direct identifiers become typed placeholders such as ``[NAME]``. Dates move by a fixed
offset per patient, so the time between events stays correct while real dates do not
appear. The offset and the pseudonyms are derived from a secret key, so no lookup table
linking them to real patients has to exist.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from collections.abc import Sequence
from datetime import date, datetime, timedelta

from notesrag.deid.rules import find_by_rules
from notesrag.deid.tagger import PhiTagger
from notesrag.schema import RawNote, SafeNote, Span
from notesrag.sections import heading_ranges

_FORMATS = (
    "%Y-%m-%d",
    "%m/%d/%Y",
    "%m/%d/%y",
    "%m-%d-%Y",
    "%m-%d-%y",
    "%B %d %Y",
    "%b %d %Y",
    "%d %B %Y",
    "%d %b %Y",
    "%d%b%Y",
)
# Gaps inside one identifier, such as the space in "Jane Doe" or the dots in a phone number.
_JOINER = re.compile(r"[ ,.\-/()']{1,2}")


def _digest(secret: str, *parts: str) -> bytes:
    return hmac.new(secret.encode(), "|".join(parts).encode(), hashlib.sha256).digest()


def pseudonym(secret: str, kind: str, value: str) -> str:
    """Stable, keyed pseudonym, for example ``patient-3f9a1c20b7``."""
    return f"{kind}-{_digest(secret, kind, value).hex()[:10]}"


def date_offset(secret: str, patient_id: str, max_days: int) -> timedelta:
    """A shift between 1 and ``max_days`` days into the past, fixed per patient."""
    number = int.from_bytes(_digest(secret, "shift", patient_id)[:8], "big")
    return timedelta(days=-(number % max_days + 1))


def parse_date(text: str) -> date | None:
    cleaned = " ".join(re.sub(r"(?<=\d)(?:st|nd|rd|th)\b|[,.]", "", text).split())
    for fmt in _FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


def merge_spans(text: str, spans: Sequence[Span]) -> list[Span]:
    """Join overlapping spans, and same-label neighbours split only by punctuation."""
    merged: list[Span] = []
    for span in sorted(spans, key=lambda s: (s.start, -s.end)):
        last = merged[-1] if merged else None
        if last is not None:
            gap = text[last.end : span.start]
            overlaps = span.start < last.end
            if overlaps or (last.label == span.label and (not gap or _JOINER.fullmatch(gap))):
                merged[-1] = Span(start=last.start, end=max(last.end, span.end), label=last.label)
                continue
        merged.append(span)
    return merged


class Deidentifier:
    """Union of rules and tagger: a token is redacted when either one flags it."""

    def __init__(self, tagger: PhiTagger | None, *, use_rules: bool = True) -> None:
        self.tagger = tagger
        self.use_rules = use_rules

    def find(self, text: str) -> list[Span]:
        spans = find_by_rules(text) if self.use_rules else []
        if self.tagger is not None:
            headings = heading_ranges(text)
            spans += [
                span
                for span in self.tagger.find(text)
                if not any(start <= span.start < end for start, end in headings)
            ]
        return merge_spans(text, spans)

    def redact(self, text: str, offset: timedelta | None = None) -> str:
        """Replace PHI. Dates that cannot be parsed in full become ``[DATE]``."""
        parts: list[str] = []
        cursor = 0
        for span in self.find(text):
            replacement = f"[{span.label}]"
            if span.label == "AGE":
                replacement = "90+"
            elif span.label == "DATE" and offset is not None:
                parsed = parse_date(text[span.start : span.end])
                if parsed is not None:
                    replacement = (parsed + offset).isoformat()
            parts += [text[cursor : span.start], replacement]
            cursor = span.end
        parts.append(text[cursor:])
        return "".join(parts)

    def deidentify(self, note: RawNote, secret: str, max_shift_days: int) -> SafeNote:
        offset = date_offset(secret, note.patient_id, max_shift_days)
        return SafeNote(
            note_id=pseudonym(secret, "note", note.note_id),
            patient_id=pseudonym(secret, "patient", note.patient_id),
            note_type=note.note_type,
            note_date=note.note_date + offset,
            text=self.redact(note.text, offset),
        )
