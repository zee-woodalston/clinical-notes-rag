"""Score de-identification against gold spans.

* ``recall``: share of PHI tokens that were removed. A miss is a privacy failure.
* ``precision``: share of removed tokens that really were PHI.
* ``clean_note_rate``: share of notes with every PHI token removed.
* ``clinical_retention``: share of clinical terms and values still readable afterwards.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

from notesrag.deid.redact import Deidentifier
from notesrag.deid.tagger import token_labels, tokenize
from notesrag.generate import DRUGS
from notesrag.schema import PHI_LABELS, RawNote

# Things a reader needs from the note, including the ones that look like names or dates.
CLINICAL = re.compile(
    r"\b(?:"
    + "|".join(DRUGS)
    + r"|Foley catheter|Parkinson disease|Graves disease|Bell palsy|Crohn disease|Babinski"
    r"|\d+(?:\.\d+)? ?mg|(?<!/)\d+/10(?!/)|BP \d+/\d+|\d+(?:\.\d+)?%|4-6 hours)",
)


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson score interval for a proportion; stable near 0 and 1."""
    if total == 0:
        return None
    p = successes / total
    denom = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denom
    half = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return float(max(centre - half, 0.0)), float(min(centre + half, 1.0))


def evaluate_deid(notes: Sequence[RawNote], deidentifier: Deidentifier) -> dict[str, Any]:
    found: Counter[str] = Counter()
    total: Counter[str] = Counter()
    removed = clean_notes = clinical_kept = clinical_total = 0
    for note in notes:
        tokens = tokenize(note.text)
        spans = deidentifier.find(note.text)
        hits = token_labels(tokens, spans)
        clean = True
        for token, gold, hit in zip(tokens, token_labels(tokens, note.phi), hits, strict=True):
            if not token.text.isalnum():
                continue
            removed += hit is not None
            if gold is not None:
                total[gold] += 1
                found[gold] += hit is not None
                clean &= hit is not None
        clean_notes += clean
        for match in CLINICAL.finditer(note.text):
            clinical_total += 1
            clinical_kept += not any(s.start < match.end() and s.end > match.start() for s in spans)
    n_phi, n_found = sum(total.values()), sum(found.values())
    return {
        "notes": len(notes),
        "phi_tokens": n_phi,
        "recall": n_found / n_phi,
        "recall_ci": wilson_interval(n_found, n_phi),
        "precision": n_found / removed if removed else 0.0,
        "clean_note_rate": clean_notes / len(notes),
        "clinical_retention": clinical_kept / clinical_total,
        "recall_by_label": {
            label: {"n": total[label], "recall": found[label] / total[label]}
            for label in PHI_LABELS
            if total[label]
        },
    }
