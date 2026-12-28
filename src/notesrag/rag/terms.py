"""Clinical vocabulary for retrieval: drugs, lay wording, and expected answer shapes.

Tuned on the dev questions only. The test questions use other wording on purpose, so
the gap between the two shows how far a hand-written list like this one carries.
"""

from __future__ import annotations

import re

# drug -> lay or class names for it. A real system would load these from RxNorm.
FORMULARY: dict[str, str] = {
    "lisinopril": r"ace inhibitor",
    "metoprolol": r"beta blocker",
    "furosemide": r"water pill|diuretic",
    "atorvastatin": r"cholesterol pill|statin",
    "metformin": r"diabetes pill",
    "apixaban": r"blood thinner|anticoagulant",
    "sertraline": r"antidepressant",
    "amlodipine": r"calcium channel blocker",
}
# Wording in a question -> terms a clinician would write in the note.
_EXPANSIONS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), terms)
    for pattern, terms in (
        *((rf"\b(?:{lay})\b", drug) for drug, lay in FORMULARY.items()),
        (
            r"\bheart\b.*\bpump|\bheart ultrasound\b|\bEF\b",
            "echocardiogram ejection fraction",
        ),
        (r"\bblood sugar\b|\bsugar test\b", "hemoglobin a1c"),
        (
            r"\bER\b|\bED\b|\bemergency (?:room|department|visit)\b",
            "brought emergency department",
        ),
        (r"\breact|\breaction\b|\ballergic\b", "allergies"),
        (r"\bcigarettes?\b|\btobacco\b|\bsmok", "smoked"),
        (r"\bhousehold\b|\bin the house\b|\blives? (?:with|at home)\b", "lives social"),
        (r"\bcome off\b|\btake away\b|\bdiscontinued\b", "stopped"),
        (r"\bstopped\b", "discontinued"),
        (r"\bseen again\b|\bback in clinic\b|\bfollow-up\b", "follow-up"),
    )
)
_DOSE_QUESTION = re.compile(r"\bdos(?:e|age)\b|\bhow (?:much|strong)\b", re.IGNORECASE)
_DOSE = re.compile(r"\d ?mg\b", re.IGNORECASE)


def expansion_terms(question: str) -> str:
    return " ".join(terms for pattern, terms in _EXPANSIONS if pattern.search(question))


def expand(question: str) -> str:
    return f"{question} {expansion_terms(question)}".strip()


def could_answer(question: str, sentence: str) -> bool:
    """False when the sentence is about another drug, or lacks a dose that was asked for."""
    asked, found = expand(question).lower(), sentence.lower()
    drugs = [drug for drug in FORMULARY if drug in asked]
    if drugs and not any(drug in found for drug in drugs):
        return False
    return not (drugs and _DOSE_QUESTION.search(question) and not _DOSE.search(sentence))
