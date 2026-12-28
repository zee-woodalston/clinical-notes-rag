"""Pattern rules for identifiers that have a recognizable shape or an obvious cue.

Rules are precise and explainable but only find what someone thought to write down.
The learned tagger in ``tagger.py`` covers names and formats without a clear pattern.
"""

from __future__ import annotations

import re

from notesrag.schema import PhiLabel, Span

_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
    r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_WORD = r"[A-Z][a-zA-Z'\-]+"
_NAME = rf"{_WORD}(?:[ ]{_WORD})?"
_STREET = r"(?:Avenue|Ave|Street|St|Road|Rd|Lane|Ln|Drive|Dr|Boulevard|Blvd|Court|Ct|Way|Place|Pl)"

# Each pattern exposes the identifier itself as group "v".
RULES: tuple[tuple[PhiLabel, re.Pattern[str]], ...] = (
    ("EMAIL", re.compile(r"(?P<v>\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+)")),
    ("PHONE", re.compile(r"(?P<v>(?:\(\d{3}\)\s?|\b\d{3}[-. ])\d{3}[-. ]\d{4}\b)")),
    ("ID", re.compile(r"(?P<v>\b\d{3}-\d{2}-\d{4}\b)")),  # Social Security number
    (
        "ID",
        re.compile(
            r"\b(?:MRN|medical record(?: number| no\.?)?|account|acct)\s*[:#]?\s*"
            r"(?P<v>\d[\d-]{4,}\d)",
            re.IGNORECASE,
        ),
    ),
    ("ID", re.compile(r"(?P<v>(?<![\d.-])\d{7,}(?![\d.-]))")),
    ("DATE", re.compile(r"(?P<v>\b\d{4}-\d{2}-\d{2}\b)")),
    (
        "DATE",
        re.compile(r"(?P<v>\b(?:0?[1-9]|1[0-2])([/-])(?:0?[1-9]|[12]\d|3[01])\2(?:\d{4}|\d{2})\b)"),
    ),
    (
        "DATE",
        re.compile(rf"(?P<v>\b{_MONTH}\.? \d{{1,2}}(?:st|nd|rd|th)?(?:,? \d{{4}})?\b)"),
    ),
    ("DATE", re.compile(rf"(?P<v>\b\d{{1,2}} {_MONTH}\.?(?:,? \d{{4}})?\b)")),
    (
        "ADDRESS",
        re.compile(rf"(?P<v>\b\d{{1,5}} (?:{_WORD} ){{1,3}}{_STREET}\b\.?(?:, {_NAME})?)"),
    ),
    ("ADDRESS", re.compile(r"\b[A-Z]{2} (?P<v>\d{5}(?:-\d{4})?)\b")),
    ("AGE", re.compile(r"(?P<v>\b(?:9\d|1[01]\d)\b)(?=[ -]years?[ -]old)")),
    ("AGE", re.compile(r"\baged (?P<v>(?:9\d|1[01]\d)\b)")),
    ("NAME", re.compile(rf"\b(?:Dr|Mr|Mrs|Ms|Miss)\.? (?P<v>{_NAME})")),
    (
        "NAME",
        re.compile(rf"(?P<v>\b{_WORD}(?: [A-Z]\.)? {_WORD}),? (?:MD|RN|NP|PA|DO)\b"),
    ),
    (
        "NAME",
        re.compile(rf"\b(?:Patient|Pt|Name|NAME): (?P<v>{_WORD}(?:, | ){_WORD})"),
    ),
)

# A leftover hit on one of these means text must not leave the trust boundary. Dates
# are left out because shifted dates are expected in de-identified text.
DIRECT_IDENTIFIERS: frozenset[PhiLabel] = frozenset({"NAME", "PHONE", "EMAIL", "ID", "ADDRESS"})


def find_by_rules(text: str) -> list[Span]:
    return [
        Span(start=match.start("v"), end=match.end("v"), label=label)
        for label, pattern in RULES
        for match in pattern.finditer(text)
    ]
