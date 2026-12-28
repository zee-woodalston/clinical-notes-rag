from __future__ import annotations

import json
from datetime import date
from types import SimpleNamespace
from typing import Any

import pytest

from conftest import make_settings
from notesrag.config import AnswerConfig, RetrievalConfig
from notesrag.rag.answer import (
    NOT_DOCUMENTED,
    ClaudeAnswerer,
    ExtractiveAnswerer,
    split_sentences,
)
from notesrag.rag.evaluate import ABLATIONS, contains_answer
from notesrag.rag.index import NoteIndex, analyze
from notesrag.rag.terms import could_answer, expand
from notesrag.schema import SafeNote


def _note(note_id: str, patient: str, day: date, dose: int) -> SafeNote:
    return SafeNote(
        note_id=note_id,
        patient_id=patient,
        note_type="Clinic Note",
        note_date=day,
        text=(
            f"Header\n\nMEDICATIONS:\n- metoprolol {dose} mg twice daily\n- apixaban 5 mg daily\n\n"
            "PLAN:\nStopped lisinopril because of dry cough. Rest at home."
        ),
    )


@pytest.fixture
def index() -> NoteIndex:
    return NoteIndex(
        [
            _note("old", "p1", date(2023, 1, 1), 25),
            _note("new", "p1", date(2023, 6, 1), 50),
            _note("other", "p2", date(2023, 9, 1), 200),
        ],
        RetrievalConfig(dense_dimensions=4),
    )


@pytest.mark.parametrize("options", ABLATIONS.values(), ids=ABLATIONS.keys())
def test_search_never_returns_another_patient(index: NoteIndex, options: dict[str, Any]) -> None:
    results = index.search("metoprolol 200 mg for p2", "p1", top_k=50, **options)
    assert results and {c.patient_id for c in results} == {"p1"}
    assert index.search("metoprolol", "nobody") == []


def test_lay_terms_and_newest_note_win(index: NoteIndex) -> None:
    question = "How much beta blocker do they take?"
    answer = ExtractiveAnswerer(index, 0.3).answer(question, index.search(question, "p1"))
    assert answer.text == "metoprolol 50 mg twice daily"
    assert answer.citations[0].note_id == "new"


def test_extractive_answerer_abstains(index: NoteIndex) -> None:
    answerer = ExtractiveAnswerer(index, 0.3)
    for question in ("What is the blood type?", "What is the dose of sertraline?"):
        answer = answerer.answer(question, index.search(question, "p1"))
        assert answer.abstained and answer.text == NOT_DOCUMENTED
    assert answerer.answer("anything", []).reason == "no_notes"


def test_text_helpers() -> None:
    assert analyze("She smokes; smoked, smoking") == ["smok"] * 3
    assert split_sentences("One. Two!\n- three") == ["One.", "Two!", "- three"]
    assert "apixaban" in expand("Is the blood thinner working?")
    assert not could_answer("What dose of apixaban?", "Continue apixaban.")
    assert not could_answer("Why was apixaban stopped?", "Stopped metformin.")


def test_contains_answer_matches_whole_values() -> None:
    assert contains_answer("metoprolol 50mg daily", "50 mg")
    assert not contains_answer("metoprolol 25 mg", "5 mg")
    assert not contains_answer("apixaban 2.5 mg", "5 mg")
    assert contains_answer("Ejection fraction of 35%.", "35%")


def test_index_needs_sections() -> None:
    note = _note("a", "p", date(2023, 1, 1), 5).model_copy(update={"text": "free text"})
    with pytest.raises(ValueError, match="Nothing to index"):
        NoteIndex([note], RetrievalConfig())


class FakeClient:
    """Stands in for the Anthropic client and records what would have been sent."""

    def __init__(self, reply: object, stop_reason: str = "end_turn") -> None:
        self.text = reply if isinstance(reply, str) else json.dumps(reply)
        self.stop_reason = stop_reason
        self.requests: list[dict[str, Any]] = []
        self.messages = self

    def create(self, **request: Any) -> Any:
        self.requests.append(request)
        block = SimpleNamespace(type="text", text=self.text)
        return SimpleNamespace(stop_reason=self.stop_reason, content=[block])


def _ask(index: NoteIndex, client: FakeClient, question: str = "metoprolol dose?") -> Any:
    cfg = AnswerConfig(provider="claude", model="test-model")
    return ClaudeAnswerer(cfg, client).answer(question, index.search(question, "p1"))


def _reply(chunk_id: str, quote: str) -> dict[str, Any]:
    return {
        "answerable": True,
        "answer": "50 mg twice daily.",
        "citations": [{"id": chunk_id, "quote": quote}],
    }


def test_llm_answer_with_real_quote_is_accepted(index: NoteIndex) -> None:
    client = FakeClient(_reply("new#1", "metoprolol 50 mg twice daily"))
    answer = _ask(index, client)
    assert answer.text == "50 mg twice daily." and answer.citations[0].note_id == "new"
    assert "p1" not in client.requests[0]["messages"][0]["content"]


@pytest.mark.parametrize(
    ("reply", "stop_reason", "reason"),
    [
        (_reply("new#1", "metoprolol 75 mg"), "end_turn", "unverified_citation"),
        (_reply("other#1", "metoprolol 200 mg"), "end_turn", "unverified_citation"),
        ({"answerable": True, "answer": "x", "citations": []}, "end_turn", "missing_citation"),
        ({"answerable": False, "answer": "", "citations": []}, "end_turn", "model_abstained"),
        ("not json", "end_turn", "invalid_model_output"),
        ("[]", "end_turn", "invalid_model_output"),
        ("", "refusal", "model_refusal"),
        ("{", "max_tokens", "model_max_tokens"),
    ],
)
def test_llm_answer_is_discarded(
    index: NoteIndex, reply: object, stop_reason: str, reason: str
) -> None:
    answer = _ask(index, FakeClient(reply, stop_reason))
    assert answer.abstained and answer.text == NOT_DOCUMENTED and answer.reason == reason


def test_nothing_is_sent_when_phi_remains(index: NoteIndex) -> None:
    client = FakeClient(_reply("new#1", "metoprolol"))
    answer = _ask(index, client, "metoprolol dose for Mr. Halloran, 804-555-0142?")
    assert answer.reason == "egress_blocked" and client.requests == []


def test_min_confidence_is_validated(tmp_path: Any) -> None:
    with pytest.raises(ValueError):
        make_settings(tmp_path, answer={"min_confidence": 1.5})
