"""Train the tagger, pick its threshold on the dev hospital, and test on a new one.

The new hospital is scored twice: as is, and after a small number of its notes have been
labeled and added to training. That curve is the practical question at every new site.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from typing import Any

import joblib
import numpy as np

from notesrag.config import DeidConfig, Settings
from notesrag.deid.evaluate import evaluate_deid
from notesrag.deid.redact import Deidentifier
from notesrag.deid.rules import find_by_rules
from notesrag.deid.tagger import PhiTagger, token_labels
from notesrag.schema import RawNote, read_jsonl, write_jsonl
from notesrag.sections import heading_ranges

logger = logging.getLogger(__name__)

_THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 2)


def _held_out(patient_id: str, fraction: float) -> bool:
    """Split by patient, not by note, so no patient is in both train and test."""
    return int(hashlib.sha256(patient_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < fraction


def choose_threshold(tagger: PhiTagger, notes: Sequence[RawNote], min_precision: float) -> float:
    """Lowest threshold that keeps precision, together with the rules, above the budget.

    Lower thresholds catch more PHI, so over-redaction is spent up to the agreed limit
    instead of stopping as soon as recall looks good on hospitals the model knows.
    """
    scores: list[float] = []
    is_phi: list[bool] = []
    for note in notes:
        tokens, proba, _ = tagger.score(note.text)
        by_rule = token_labels(tokens, find_by_rules(note.text))
        headings = heading_ranges(note.text)
        for token, p, gold, rule in zip(
            tokens, proba, token_labels(tokens, note.phi), by_rule, strict=True
        ):
            if token.text.isalnum() and not any(a <= token.start < b for a, b in headings):
                scores.append(1.0 if rule is not None else float(p))
                is_phi.append(gold is not None)
    proba_all, phi = np.array(scores), np.array(is_phi)
    for threshold in _THRESHOLDS:
        if phi[proba_all >= threshold].mean() >= min_precision:
            return float(threshold)
    logger.warning("Precision %.2f not reached on dev; using the top threshold", min_precision)
    return float(_THRESHOLDS[-1])


def split_notes(notes: Sequence[RawNote], cfg: DeidConfig) -> dict[str, list[RawNote]]:
    splits: dict[str, list[RawNote]] = {"train": [], "seen_hospitals": [], "dev": []}
    splits |= {"onboarding": [], "test": []}
    for note in notes:
        if note.hospital in cfg.train_hospitals:
            held_out = _held_out(note.patient_id, cfg.heldout_fraction)
            splits["seen_hospitals" if held_out else "train"].append(note)
        elif note.hospital == cfg.dev_hospital:
            splits["dev"].append(note)
        elif note.hospital == cfg.test_hospital:
            onboarding = _held_out(note.patient_id, cfg.heldout_fraction)
            splits["onboarding" if onboarding else "test"].append(note)
    empty = [name for name, items in splits.items() if not items]
    if empty:
        raise ValueError(f"No notes for split(s) {empty}; check deid hospitals and n_patients")
    return splits


def train_deidentifier(
    notes: Sequence[RawNote], cfg: DeidConfig, seed: int
) -> tuple[Deidentifier, dict[str, Any]]:
    splits = split_notes(notes, cfg)
    if cfg.onboarding_notes[-1] > len(splits["onboarding"]):
        logger.warning("Only %d onboarding notes are available", len(splits["onboarding"]))
    curve: list[dict[str, Any]] = []
    known = PhiTagger(seed).encode(splits["train"])
    for n_labeled in cfg.onboarding_notes:
        extra = splits["onboarding"][:n_labeled]
        tagger = PhiTagger(seed)
        tagger.fit(known, *([tagger.encode(extra)] if extra else []))
        tagger.threshold = choose_threshold(tagger, splits["dev"], cfg.min_precision)
        result = evaluate_deid(splits["test"], Deidentifier(tagger))
        curve.append({"labeled_notes": len(extra), "threshold": tagger.threshold, **result})
    final = Deidentifier(tagger)
    methods = {
        "rules": Deidentifier(None),
        "tagger": Deidentifier(tagger, use_rules=False),
        "combined": final,
    }
    metrics = {
        "threshold": tagger.threshold,
        "train_notes": len(splits["train"]),
        "onboarding": curve,
        "test": {name: evaluate_deid(splits["test"], method) for name, method in methods.items()},
        "seen_hospitals": evaluate_deid(splits["seen_hospitals"], final),
    }
    return final, metrics


def deidentify_corpus(settings: Settings) -> dict[str, Any]:
    paths, cfg = settings.paths, settings.deid
    notes = read_jsonl(paths.raw_notes, RawNote)
    deidentifier, metrics = train_deidentifier(notes, cfg, settings.generator.seed)
    secret = cfg.secret.get_secret_value()
    safe = [deidentifier.deidentify(note, secret, cfg.max_shift_days) for note in notes]
    write_jsonl(paths.safe_notes, safe)
    paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"deidentifier": deidentifier, "metrics": metrics}, paths.deid_model)
    test = metrics["test"]["combined"]
    logger.info(
        "De-identified %d notes; new-hospital recall %.4f, precision %.3f (threshold %.2f)",
        len(safe),
        test["recall"],
        test["precision"],
        metrics["threshold"],
    )
    return metrics
