from __future__ import annotations

from datetime import date, timedelta

import joblib
import pytest

from notesrag.config import Settings
from notesrag.deid.evaluate import evaluate_deid, wilson_interval
from notesrag.deid.redact import (
    Deidentifier,
    date_offset,
    merge_spans,
    parse_date,
    pseudonym,
)
from notesrag.deid.rules import find_by_rules
from notesrag.deid.tagger import token_labels, tokenize
from notesrag.deid.train import split_notes
from notesrag.schema import RawNote, SafeNote, Span, read_jsonl
from notesrag.sections import split_sections

RULES_ONLY = Deidentifier(None)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Call (804) 555-0142 today", "Call [PHONE] today"),
        ("MRN: 12345678", "MRN: [ID]"),
        ("SSN 078-05-1120", "SSN [ID]"),
        ("write to jdoe@clinic.example", "write to [EMAIL]"),
        ("Seen by Dr. Maria Foley", "Seen by Dr. [NAME]"),
        ("lives at 12 Ridge Road, Ashby, VA 23220", "lives at [ADDRESS], VA [ADDRESS]"),
        ("Patient aged 93 seen", "Patient aged 90+ seen"),
        ("Patient aged 72 seen", "Patient aged 72 seen"),
    ],
)
def test_rules_redact_identifiers(text: str, expected: str) -> None:
    assert RULES_ONLY.redact(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Foley catheter in place",
        "No signs of Parkinson disease or Bell palsy",
        "BP 128/76, pain 5/10",
        "metoprolol 100 mg every 4-6 hours",
        "Hemoglobin A1c 7.4%",
    ],
)
def test_rules_keep_clinical_text(text: str) -> None:
    assert find_by_rules(text) == []


@pytest.mark.parametrize(
    "text",
    ["2023-03-04", "03/04/2023", "3/4/23", "3-4-23", "March 4, 2023", "4 Mar 2023", "04MAR2023"],
)
def test_parse_date_formats(text: str) -> None:
    assert parse_date(text) == date(2023, 3, 4)


def test_date_shift_keeps_intervals_and_hides_partial_dates() -> None:
    offset = timedelta(days=-10)
    text = "Admitted 03/11/2023, discharged 03/15/2023, called March 20th."
    assert (
        RULES_ONLY.redact(text, offset)
        == "Admitted 2023-03-01, discharged 2023-03-05, called [DATE]."
    )


def test_pseudonyms_and_offsets_depend_on_the_secret() -> None:
    assert pseudonym("a", "patient", "P1") == pseudonym("a", "patient", "P1")
    assert pseudonym("a", "patient", "P1") != pseudonym("b", "patient", "P1")
    offsets = {date_offset("a", f"P{i}", 365).days for i in range(200)}
    assert min(offsets) >= -365 and max(offsets) <= -1 and len(offsets) > 100


def test_merge_spans_joins_overlaps_and_neighbours() -> None:
    text = "Jane Doe and Bob"
    spans = [
        Span(start=13, end=16, label="NAME"),
        Span(start=5, end=8, label="NAME"),
        Span(start=0, end=4, label="NAME"),
        Span(start=2, end=6, label="ID"),
    ]
    assert [(s.start, s.end) for s in merge_spans(text, spans)] == [(0, 8), (13, 16)]


def test_token_labels_and_mixed_tokens() -> None:
    text = "A1c for Jane Doe"
    tokens = tokenize(text)
    assert [t.text for t in tokens] == ["A1c", "for", "Jane", "Doe"]
    labels = token_labels(tokens, [Span(start=8, end=16, label="NAME")])
    assert labels == [None, None, "NAME", "NAME"]


def test_evaluation_counts_misses_and_lost_clinical_terms() -> None:
    note = RawNote(
        note_id="N1",
        patient_id="P1",
        hospital="x",
        note_type="t",
        note_date=date(2023, 1, 1),
        text="Dr. Foley placed a Foley catheter for keisha",
        phi=(Span(start=4, end=9, label="NAME"), Span(start=38, end=44, label="NAME")),
    )
    result = evaluate_deid([note], RULES_ONLY)
    assert result["recall"] == 0.5 and result["precision"] == 1.0
    assert result["clean_note_rate"] == 0.0 and result["clinical_retention"] == 1.0


def test_wilson_interval() -> None:
    assert wilson_interval(0, 0) is None
    low, high = wilson_interval(5, 10)  # type: ignore[misc]
    assert low == pytest.approx(0.2366, abs=1e-3) and low < 0.5 < high


def test_splits_share_no_patients(built: Settings) -> None:
    splits = split_notes(read_jsonl(built.paths.raw_notes, RawNote), built.deid)
    patients = [{n.patient_id for n in notes} for notes in splits.values()]
    assert sum(len(p) for p in patients) == len(set().union(*patients))
    with pytest.raises(ValueError, match="No notes"):
        split_notes(splits["train"], built.deid)


def test_onboarding_improves_a_new_hospital(built: Settings) -> None:
    metrics = joblib.load(built.paths.deid_model)["metrics"]
    before, after = metrics["onboarding"]
    assert after["recall"] > before["recall"]
    assert after["recall"] > 0.95
    assert metrics["test"]["combined"]["recall"] > metrics["test"]["rules"]["recall"]


def test_safe_notes_carry_no_structured_identifiers(built: Settings) -> None:
    raw = read_jsonl(built.paths.raw_notes, RawNote)
    safe = read_jsonl(built.paths.safe_notes, SafeNote)
    assert len(raw) == len(safe)
    for before, after in zip(raw, safe, strict=True):
        assert before.patient_id not in after.model_dump_json()
        assert before.note_date > after.note_date
        for span in before.phi:
            if span.label in ("ID", "PHONE", "EMAIL"):
                assert before.text[span.start : span.end] not in after.text


def test_split_sections_understands_each_hospital() -> None:
    for heading in ("HPI:", "## History", "HISTORY OF PRESENT ILLNESS:"):
        assert split_sections(f"top\n\n{heading}\nBetter.\n\nPLAN:\nRest.") == [
            ("Header", "top"),
            ("History", "Better."),
            ("Plan", "Rest."),
        ]
    assert split_sections("no headings here") == [("Header", "no headings here")]
