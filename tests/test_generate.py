from __future__ import annotations

import re

import pytest

from notesrag.config import GeneratorConfig
from notesrag.generate import DRUGS, QUESTIONS, extract_spans, generate, phi
from notesrag.rag.evaluate import contains_answer
from notesrag.rag.terms import FORMULARY

CFG = GeneratorConfig(seed=3, n_patients=60)


def test_extract_spans_returns_exact_offsets() -> None:
    text, spans = extract_spans(f"Seen by {phi('NAME', 'Ana Cruz')} on {phi('DATE', '1/2/23')}.")
    assert text == "Seen by Ana Cruz on 1/2/23."
    assert [(text[s.start : s.end], s.label) for s in spans] == [
        ("Ana Cruz", "NAME"),
        ("1/2/23", "DATE"),
    ]


def test_generator_is_deterministic() -> None:
    assert generate(CFG) == generate(CFG)


def test_no_markers_left_and_phone_numbers_are_fictional() -> None:
    notes, _ = generate(CFG)
    for note in notes:
        assert not re.search("[⟦⟧|]", note.text.split("\n\n", 1)[1])
        for span in note.phi:
            value = note.text[span.start : span.end]
            assert value.strip() == value and value
            if span.label == "PHONE":
                assert re.search(r"555\D01\d\d$", value)


def test_every_gold_answer_is_in_its_evidence() -> None:
    notes, questions = generate(CFG)
    by_id = {n.note_id: n for n in notes}
    for q in questions:
        assert (q.answer is None) == (not q.evidence)
        for note_id in q.evidence:
            assert by_id[note_id].patient_id == q.patient_id
            assert contains_answer(by_id[note_id].text, q.answer or ""), q


@pytest.mark.parametrize("topic", QUESTIONS)
def test_dev_and_test_wording_never_overlap(topic: str) -> None:
    dev = {t for style in QUESTIONS[topic].values() for t in style["dev"]}
    test = {t for style in QUESTIONS[topic].values() for t in style["test"]}
    assert dev and test and not dev & test


def test_formulary_covers_generated_drugs() -> None:
    assert set(FORMULARY) == set(DRUGS)
