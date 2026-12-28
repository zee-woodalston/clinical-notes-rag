"""Quality gates and the Markdown evaluation report."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from notesrag.config import Settings


@dataclass(frozen=True)
class Gate:
    name: str
    value: float
    minimum: float

    @property
    def passed(self) -> bool:
        return self.value >= self.minimum


def check_gates(settings: Settings, deid: dict[str, Any], rag: dict[str, Any]) -> list[Gate]:
    g, test, answers = settings.gates, deid["test"]["combined"], rag["answers"]

    def rate(name: str) -> float:
        value = answers[name]["rate"]
        return 0.0 if value is None else float(value)

    return [
        Gate("De-identification recall", test["recall"], g.min_deid_recall),
        Gate("De-identification precision", test["precision"], g.min_deid_precision),
        Gate("Clinical terms kept", test["clinical_retention"], g.min_clinical_retention),
        Gate("Retrieval recall", rag["retrieval"]["recall"], g.min_retrieval_recall),
        Gate("Answer accuracy", rate("answer_accuracy"), g.min_answer_accuracy),
        Gate(
            "Precision when answering",
            rate("precision_when_answering"),
            g.min_precision_when_answering,
        ),
        Gate("Abstention recall", rate("abstention_recall"), g.min_abstention_recall),
    ]


def _pct(value: float | None) -> str:
    """One decimal, but never rounded up to 100% while something was missed."""
    if value is None:
        return "n/a"
    return ">99.9%" if 0.9995 <= value < 1 else f"{value:.1%}"


def _rate(metric: dict[str, Any]) -> str:
    if metric["rate"] is None:
        return "n/a"
    low, high = metric["ci"]
    return f"{_pct(metric['rate'])} ({low:.1%} to {high:.1%})"


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)


def render_report(
    settings: Settings, deid: dict[str, Any], rag: dict[str, Any], gates: Sequence[Gate]
) -> str:
    k, answers, dev = rag["top_k"], rag["answers"], rag["dev_answers"]
    first, last = deid["onboarding"][0], deid["onboarding"][-1]
    gate_table = _table(
        ["Gate", "Result", "Minimum", "Status"],
        [[g.name, _pct(g.value), _pct(g.minimum), "pass" if g.passed else "FAIL"] for g in gates],
    )
    curve = _table(
        ["Labeled notes from the new hospital", "Recall", "Precision", "Notes with no PHI left"],
        [
            [
                c["labeled_notes"],
                _pct(c["recall"]),
                _pct(c["precision"]),
                _pct(c["clean_note_rate"]),
            ]
            for c in deid["onboarding"]
        ],
    )
    methods = _table(
        ["Method", "Recall", "Precision", "Notes with no PHI left", "Clinical terms kept"],
        [
            [
                name,
                _pct(m["recall"]),
                _pct(m["precision"]),
                _pct(m["clean_note_rate"]),
                _pct(m["clinical_retention"]),
            ]
            for name, m in deid["test"].items()
        ],
    )
    labels = _table(
        [
            "PHI type",
            "Tokens",
            "Recall with no local notes",
            f"Recall with {last['labeled_notes']}",
        ],
        [
            [label, m["n"], _pct(first["recall_by_label"][label]["recall"]), _pct(m["recall"])]
            for label, m in last["recall_by_label"].items()
        ],
    )
    ablation = _table(
        ["Retrieval", f"Recall@{k}", "MRR", f"Recall@{k}, paraphrased only"],
        [
            [
                name,
                _pct(m["all"]["recall"]),
                f"{m['all']['mrr']:.3f}",
                _pct(m["paraphrase"]["recall"]),
            ]
            for name, m in rag["ablation"].items()
        ],
    )
    outcomes = _table(
        ["Metric", "Dev wording", "Test wording (95% interval)"],
        [
            [title, _pct(dev[key]["rate"]), _rate(answers[key])]
            for title, key in (
                ("Right when it answers", "precision_when_answering"),
                ("Abstains when the chart has no answer", "abstention_recall"),
                ("Answers correctly when the chart has one", "answer_accuracy"),
                ("Abstains although the chart has one", "over_abstention"),
            )
        ],
    )
    topics = _table(
        ["Topic", "Questions", "Answered correctly"],
        [[t.replace("_", " "), m["n"], _pct(m["rate"])] for t, m in answers["by_topic"].items()],
    )
    model = f" ({settings.answer.model})" if rag["provider"] == "claude" else ""
    return f"""# Evaluation report

> Generated automatically by `cnrag evaluate` on {datetime.now(tz=UTC):%Y-%m-%d}.
> Measured **only on synthetic notes**. Not for clinical use.

## Quality gates
{gate_table}

## De-identification
Scored on hospital `{settings.deid.test_hospital}`, whose templates, date formats and
surnames differ from the {deid["train_notes"]} training notes. Recall is the share of PHI
tokens removed.

### What onboarding a new hospital takes
{curve}

On held-out patients from the hospitals it was trained on, recall is
{_pct(deid["seen_hospitals"]["recall"])}. That number alone would have hidden the drop above.

### Rules, tagger and both ({last["labeled_notes"]} labeled notes)
{methods}

### By PHI type
{labels}

## Retrieval
{rag["retrieval"]["n"]} answerable test questions. A hit is a chunk from the right note that
contains the answer.

{ablation}

## Answers
Answerer: **{rag["provider"]}**{model}. Test questions use wording and patients that were
not used for tuning. An answer counts only if the value is right and the cited note supports it.

{outcomes}

{topics}

Accuracy by wording: direct {_rate(answers["by_style"]["direct"])},
paraphrased {_rate(answers["by_style"]["paraphrase"])}.

## Limitations
* The notes are generated from templates. Real notes are longer, messier and more varied, so
  expect lower numbers and measure again before relying on this.
* {_pct(1 - last["clean_note_rate"])} of test notes still contain at least one missed PHI token.
  A real release needs human review of a sample, not just an automated pass.
* The gap between dev and test wording comes from the hand-written vocabulary in
  `rag/terms.py`, which was tuned on the dev wording.
* The same author wrote the notes, the questions and the vocabulary.
"""
