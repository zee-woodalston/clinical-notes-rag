"""Evaluate retrieval and answers against questions with known answers and sources.

The abstention threshold is tuned on the dev questions only. Test questions come from
other patients and use wording that never appears in dev.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from notesrag.config import Settings
from notesrag.deid.evaluate import wilson_interval
from notesrag.deid.redact import pseudonym
from notesrag.rag.answer import Answer, Answerer, ClaudeAnswerer, ExtractiveAnswerer
from notesrag.rag.index import NoteIndex
from notesrag.schema import Question

logger = logging.getLogger(__name__)

ABLATIONS: dict[str, dict[str, Any]] = {
    "BM25": {"mode": "bm25", "expand_queries": False},
    "Dense (LSA)": {"mode": "dense", "expand_queries": False},
    "Hybrid": {"mode": "hybrid", "expand_queries": False},
    "BM25 + expansion": {"mode": "bm25", "expand_queries": True},
    "Dense + expansion": {"mode": "dense", "expand_queries": True},
    "Hybrid + expansion": {"mode": "hybrid", "expand_queries": True},
}


def to_safe_ids(questions: Sequence[Question], secret: str) -> list[Question]:
    """Point gold evidence at the pseudonymous ids used after de-identification."""
    return [
        q.model_copy(
            update={
                "patient_id": pseudonym(secret, "patient", q.patient_id),
                "evidence": tuple(pseudonym(secret, "note", e) for e in q.evidence),
            }
        )
        for q in questions
    ]


def _normalize(text: str) -> str:
    text = re.sub(r"(\d) ?mg\b", r"\1 mg", text.lower())
    return " ".join(re.sub(r"[^\w.%/ -]", " ", text).split())


def contains_answer(text: str, answer: str) -> bool:
    """Whole-word match, so that "5 mg" is not found inside "25 mg"."""
    pattern = rf"(?<![\w.]){re.escape(_normalize(answer))}(?!\w)"
    return re.search(pattern, _normalize(text)) is not None


def evaluate_retrieval(
    index: NoteIndex, questions: Sequence[Question], **options: Any
) -> dict[str, float]:
    """Recall@k and MRR: a hit is a chunk from a gold note that contains the answer."""
    hits: list[bool] = []
    reciprocal: list[float] = []
    for q in questions:
        if q.answer is None:
            continue
        ranks = [
            rank
            for rank, chunk in enumerate(index.search(q.text, q.patient_id, **options), start=1)
            if chunk.note_id in q.evidence and contains_answer(chunk.text, q.answer)
        ]
        hits.append(bool(ranks))
        reciprocal.append(1 / ranks[0] if ranks else 0.0)
    return {
        "n": len(hits),
        "recall": float(np.mean(hits)),
        "mrr": float(np.mean(reciprocal)),
    }


def is_correct(answer: Answer, q: Question) -> bool:
    """Right value and at least one citation to a note that supports it."""
    return (
        q.answer is not None
        and not answer.abstained
        and contains_answer(answer.text, q.answer)
        and any(c.note_id in q.evidence for c in answer.citations)
    )


def _rate(outcomes: Sequence[bool]) -> dict[str, Any]:
    good, n = int(np.sum(outcomes)), len(outcomes)
    return {"n": n, "rate": good / n if n else None, "ci": wilson_interval(good, n)}


def summarize(questions: Sequence[Question], answers: Sequence[Answer]) -> dict[str, Any]:
    pairs = list(zip(questions, answers, strict=True))
    answerable = [(q, a) for q, a in pairs if q.answer is not None]
    given = [(q, a) for q, a in pairs if not a.abstained]
    return {
        "answer_accuracy": _rate([is_correct(a, q) for q, a in answerable]),
        "abstention_recall": _rate([a.abstained for q, a in pairs if q.answer is None]),
        "precision_when_answering": _rate([is_correct(a, q) for q, a in given]),
        "over_abstention": _rate([a.abstained for _, a in answerable]),
        "by_style": {
            style: _rate([is_correct(a, q) for q, a in answerable if q.style == style])
            for style in ("direct", "paraphrase")
        },
        "by_topic": {
            topic: _rate([is_correct(a, q) for q, a in answerable if q.topic == topic])
            for topic in dict.fromkeys(q.topic for q, _ in answerable)
        },
    }


def tune_threshold(index: NoteIndex, dev: Sequence[Question]) -> float:
    """Threshold with the best mean of answer accuracy and abstention recall on dev."""
    raw = ExtractiveAnswerer(index, threshold=0.0)
    answers = [raw.answer(q.text, index.search(q.text, q.patient_id)) for q in dev]
    right = np.array([is_correct(a, q) for q, a in zip(dev, answers, strict=True)])
    confidence = np.array([a.confidence for a in answers])
    answerable = np.array([q.answer is not None for q in dev])

    def balance(threshold: float) -> float:
        kept = confidence >= threshold
        return float(((right & kept)[answerable].mean() + (~kept)[~answerable].mean()) / 2)

    return float(max(np.round(np.arange(0.05, 1.0, 0.05), 2), key=balance))


def evaluate_rag(
    settings: Settings,
    index: NoteIndex,
    questions: Sequence[Question],
    *,
    client: Any | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    safe = to_safe_ids(questions, settings.deid.secret.get_secret_value())
    dev = [q for q in safe if q.split == "dev"]
    test = [q for q in safe if q.split == "test"]
    threshold = settings.answer.min_confidence
    answerer: Answerer = ExtractiveAnswerer(index, threshold)
    if settings.answer.provider == "claude":
        answerer = ClaudeAnswerer(settings.answer, client)
    scored = test[:limit] if limit else test
    answers = [answerer.answer(q.text, index.search(q.text, q.patient_id)) for q in scored]
    dev_answers = [
        ExtractiveAnswerer(index, threshold).answer(q.text, index.search(q.text, q.patient_id))
        for q in dev
    ]
    paraphrased = [q for q in test if q.style == "paraphrase"]
    metrics: dict[str, Any] = {
        "provider": settings.answer.provider,
        "threshold": threshold,
        "dev_threshold": tune_threshold(index, dev),
        "top_k": settings.retrieval.top_k,
        "retrieval": evaluate_retrieval(index, test),
        "ablation": {
            name: {
                "all": evaluate_retrieval(index, test, **options),
                "paraphrase": evaluate_retrieval(index, paraphrased, **options),
            }
            for name, options in ABLATIONS.items()
        },
        "answers": summarize(scored, answers),
        "dev_answers": summarize(dev, dev_answers),
    }
    logger.info(
        "Test questions: retrieval recall@%d %.3f, answer accuracy %.3f, abstention recall %.3f",
        settings.retrieval.top_k,
        metrics["retrieval"]["recall"],
        metrics["answers"]["answer_accuracy"]["rate"] or 0.0,
        metrics["answers"]["abstention_recall"]["rate"] or 0.0,
    )
    return metrics
