"""Learned PHI tagger: logistic regression over each token and its neighbours.

A small linear model keeps the project light and runs on a laptop without downloads,
and its features can be inspected. The decision threshold favours recall, because a
missed identifier costs far more than an over-redacted word.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier

from notesrag.schema import PHI_LABELS, PhiLabel, RawNote, Span

# "A1c" stays whole; a compact date such as 05MAR2023 still splits into its parts.
_TOKEN = re.compile(r"\b[A-Za-z]\d[A-Za-z]\b|[A-Za-z]+|\d+|[^\w\s]")
_OUTSIDE = 0


@dataclass(frozen=True)
class Token:
    start: int
    end: int
    text: str


def tokenize(text: str) -> list[Token]:
    return [Token(m.start(), m.end(), m.group()) for m in _TOKEN.finditer(text)]


def _shape(token: str) -> str:
    if token.isdigit():
        return f"d{len(token)}"
    if token.isalpha():
        if len(token) == 1:
            return "X" if token.isupper() else "x"
        return "XX" if token.isupper() else "Xx" if token[0].isupper() else "xx"
    return token


def _features(text: str, tokens: Sequence[Token]) -> Iterator[list[str]]:
    lowered = [t.text.lower() for t in tokens]
    shapes = [_shape(t.text) for t in tokens]
    # Digits are reduced to their length so the model learns formats, not values.
    words = [s if t.text.isdigit() else w for t, w, s in zip(tokens, lowered, shapes, strict=True)]
    starts_line = [
        i == 0 or "\n" in text[tokens[i - 1].end : t.start] for i, t in enumerate(tokens)
    ]
    for i in range(len(tokens)):
        row = [f"w={words[i]}", f"s={shapes[i]}", f"suffix={words[i][-3:]}"]
        if starts_line[i]:
            row.append("starts_line")
        for offset in (-3, -2, -1, 1, 2, 3):
            j = i + offset
            inside = 0 <= j < len(tokens)
            row.append(f"w{offset}={words[j] if inside else '<edge>'}")
            row.append(f"s{offset}={shapes[j] if inside else '<edge>'}")
        previous = shapes[i - 1] if i else "<edge>"
        following = shapes[i + 1] if i + 1 < len(tokens) else "<edge>"
        row.append(f"s3={previous}|{shapes[i]}|{following}")
        yield row


def token_labels(tokens: Sequence[Token], spans: Sequence[Span]) -> list[PhiLabel | None]:
    """The label of the span each token overlaps, or None outside all spans."""
    labels: list[PhiLabel | None] = [None] * len(tokens)
    ends = [token.end for token in tokens]
    for span in spans:
        i = bisect_right(ends, span.start)
        while i < len(tokens) and tokens[i].start < span.end:
            labels[i] = span.label
            i += 1
    return labels


class PhiTagger:
    def __init__(self, seed: int = 42, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self._hasher = FeatureHasher(n_features=2**18, input_type="string")
        self._model = SGDClassifier(
            loss="log_loss",
            alpha=1e-6,
            max_iter=20,
            random_state=seed,
            average=True,
            n_jobs=-1,
        )

    def encode(self, notes: Sequence[RawNote]) -> tuple[sparse.csr_matrix, np.ndarray]:
        """Feature matrix and class numbers for every token of the labeled notes."""
        rows: list[list[str]] = []
        target: list[int] = []
        for note in notes:
            tokens = tokenize(note.text)
            rows += _features(note.text, tokens)
            target += [
                PHI_LABELS.index(label) + 1 if label else _OUTSIDE
                for label in token_labels(tokens, note.phi)
            ]
        return self._hasher.transform(rows), np.array(target)

    def fit(self, *parts: tuple[sparse.csr_matrix, np.ndarray]) -> PhiTagger:
        """Fit on one or more encoded sets of notes."""
        self._model.fit(sparse.vstack([x for x, _ in parts]), np.concatenate([y for _, y in parts]))
        return self

    def score(self, text: str) -> tuple[list[Token], np.ndarray, list[PhiLabel]]:
        """Tokens, the probability that each is PHI, and its most likely PHI label."""
        tokens = tokenize(text)
        if not tokens:
            return [], np.zeros(0), []
        proba = self._model.predict_proba(self._hasher.transform(_features(text, tokens)))
        classes = list(self._model.classes_)
        outside = classes.index(_OUTSIDE)
        inside = proba.copy()
        inside[:, outside] = -1.0
        labels = [PHI_LABELS[classes[k] - 1] for k in inside.argmax(axis=1)]
        return tokens, 1.0 - proba[:, outside], labels

    def find(self, text: str) -> list[Span]:
        tokens, scores, labels = self.score(text)
        return [
            Span(start=token.start, end=token.end, label=label)
            for token, score, label in zip(tokens, scores, labels, strict=True)
            if score >= self.threshold and token.text.isalnum()
        ]
