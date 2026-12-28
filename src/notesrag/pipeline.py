"""Pipeline steps: generate -> deid -> index -> evaluate."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from typing import Any

import joblib

from notesrag.config import Settings
from notesrag.deid.train import deidentify_corpus
from notesrag.generate import generate_to_disk
from notesrag.rag.evaluate import evaluate_rag
from notesrag.rag.index import NoteIndex
from notesrag.report import check_gates, render_report
from notesrag.schema import Question, SafeNote, read_jsonl

logger = logging.getLogger(__name__)


class GateError(RuntimeError):
    """At least one evaluation result is below its configured minimum."""


def generate_step(settings: Settings) -> None:
    generate_to_disk(settings.generator, settings.paths)


def deid_step(settings: Settings) -> None:
    deidentify_corpus(settings)


def index_step(settings: Settings) -> None:
    """Build the index. Only de-identified notes are ever read here."""
    notes = read_jsonl(settings.paths.safe_notes, SafeNote)
    NoteIndex(notes, settings.retrieval).save(settings.paths.index)


def evaluate_step(
    settings: Settings, *, limit: int | None = None, client: Any | None = None
) -> None:
    """Score everything, write the report, then fail if a gate is not met."""
    paths = settings.paths
    deid = joblib.load(paths.deid_model)["metrics"]
    index = NoteIndex.load(paths.index)
    questions = read_jsonl(paths.questions, Question)
    rag = evaluate_rag(settings, index, questions, limit=limit, client=client)
    gates = check_gates(settings, deid, rag)
    metrics = {"deid": deid, "rag": rag, "gates": [vars(g) | {"passed": g.passed} for g in gates]}
    (paths.artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    report = render_report(settings, deid, rag, gates)
    (paths.artifacts_dir / "evaluation_report.md").write_text(report, encoding="utf-8")
    failed = [f"{g.name} {g.value:.3f} < {g.minimum:.3f}" for g in gates if not g.passed]
    if failed:
        raise GateError("; ".join(failed))
    logger.info("All %d quality gates passed", len(gates))


STEPS: dict[str, Callable[[Settings], None]] = {
    "generate": generate_step,
    "deid": deid_step,
    "index": index_step,
    "evaluate": evaluate_step,
}


def run_steps(settings: Settings, names: list[str] | None = None) -> None:
    """Run steps in order. An exception stops everything after it."""
    for name, step in STEPS.items():
        if names is None or name in names:
            started = time.perf_counter()
            step(settings)
            logger.info("%-10s done in %.1fs", name, time.perf_counter() - started)
