"""Section headings used to split notes, as they appear at each hospital.

Onboarding a hospital means adding its headings here, like any interface mapping. The
same list stops the tagger from mistaking a title-case heading for a person's name.
"""

from __future__ import annotations

import re

_ALIASES: dict[str, tuple[str, ...]] = {
    "History": ("history of present illness", "history", "hpi"),
    "Social history": ("social history", "social hx"),
    "Allergies": ("allergies",),
    "Exam": ("physical exam", "exam"),
    "Results": ("results", "pertinent results", "data"),
    "Medications": ("medications", "current medications", "meds"),
    "Plan": ("assessment and plan", "plan", "a/p"),
    "Phone call": ("telephone encounter", "phone call", "phone note"),
}
_CANONICAL = {alias: name for name, aliases in _ALIASES.items() for alias in aliases}
_HEADING = re.compile(
    r"^(?:#+ )?("
    + "|".join(sorted((re.escape(a) for a in _CANONICAL), key=len, reverse=True))
    + r"):?[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)


def heading_ranges(text: str) -> list[tuple[int, int]]:
    return [match.span() for match in _HEADING.finditer(text)]


def split_sections(text: str) -> list[tuple[str, str]]:
    """``(canonical section, body)`` pairs. Text before the first heading is ``Header``."""
    matches = list(_HEADING.finditer(text))
    first = matches[0].start() if matches else len(text)
    sections = [("Header", text[:first].strip())]
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections.append((_CANONICAL[match.group(1).lower()], text[match.end() : end].strip()))
    return [(name, body) for name, body in sections if body]
