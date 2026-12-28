"""Section-aware chunking and hybrid retrieval, always limited to one patient.

* **BM25** finds exact terms such as drug names and lab names.
* **Dense** retrieval compares latent semantic vectors (TF-IDF reduced with SVD).
* **Hybrid** merges both rankings with reciprocal rank fusion.

Query expansion adds the clinical wording for common lay terms, so "blood thinner"
can find "apixaban".
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.preprocessing import normalize

from notesrag.config import RetrievalConfig
from notesrag.rag.terms import expand
from notesrag.schema import SafeNote
from notesrag.sections import split_sections

logger = logging.getLogger(__name__)

_STOPWORDS = frozenset(
    [
        "a",
        "after",
        "an",
        "and",
        "any",
        "are",
        "at",
        "be",
        "been",
        "because",
        "by",
        "can",
        "could",
        "current",
        "currently",
        "did",
        "do",
        "does",
        "for",
        "from",
        "has",
        "had",
        "have",
        "he",
        "how",
        "i",
        "in",
        "is",
        "it",
        "last",
        "latest",
        "many",
        "me",
        "most",
        "much",
        "need",
        "now",
        "of",
        "on",
        "or",
        "our",
        "patient",
        "reason",
        "recent",
        "result",
        "say",
        "she",
        "should",
        "show",
        "so",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
    ]
)
_SUFFIX = re.compile(r"(?:ing|ed|es|er|e|s)$")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    note_id: str
    patient_id: str
    note_type: str
    note_date: date
    section: str
    text: str


def _stem(token: str) -> str:
    """Light stemming, so that smokes, smoked and smoking all match."""
    stem = _SUFFIX.sub("", token)
    return stem if len(stem) >= 3 else token


def analyze(text: str) -> list[str]:
    """Lowercased, stemmed words and numbers without stop words."""
    tokens = re.findall(r"[a-z]+\d*[a-z]*|\d+(?:\.\d+)?", text.lower())
    return [_stem(t) for t in tokens if t not in _STOPWORDS]


def chunk_note(note: SafeNote) -> list[Chunk]:
    return [
        Chunk(
            chunk_id=f"{note.note_id}#{position}",
            note_id=note.note_id,
            patient_id=note.patient_id,
            note_type=note.note_type,
            note_date=note.note_date,
            section=section,
            text=body,
        )
        for position, (section, body) in enumerate(split_sections(note.text))
        if section != "Header"  # demographics only, nothing left after de-identification
    ]


class NoteIndex:
    def __init__(self, notes: Sequence[SafeNote], cfg: RetrievalConfig) -> None:
        self.chunks = [chunk for note in notes for chunk in chunk_note(note)]
        if not self.chunks:
            raise ValueError("Nothing to index: no note has a recognized section")
        self.cfg = cfg
        self._rows: dict[str, list[int]] = {}
        for row, chunk in enumerate(self.chunks):
            self._rows.setdefault(chunk.patient_id, []).append(row)

        self._vectorizer = CountVectorizer(analyzer=analyze)
        counts = self._vectorizer.fit_transform(
            f"{c.note_type} {c.section} {c.text}" for c in self.chunks
        ).tocsr()
        self._bm25 = self._bm25_weights(counts)
        self._tfidf = TfidfTransformer(sublinear_tf=True).fit(counts)
        dimensions = min(cfg.dense_dimensions, min(counts.shape) - 1)
        self._svd = TruncatedSVD(dimensions, random_state=0)
        self._dense = normalize(self._svd.fit_transform(self._tfidf.transform(counts)))

    @staticmethod
    def _bm25_weights(
        counts: sparse.csr_matrix, k1: float = 1.2, b: float = 0.75
    ) -> sparse.csr_matrix:
        n_docs = counts.shape[0]
        lengths = np.asarray(counts.sum(axis=1)).ravel()
        doc_freq = np.bincount(counts.indices, minlength=counts.shape[1])
        idf = np.log(1 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
        weights = counts.tocoo().astype(float)
        norm = k1 * (1 - b + b * lengths[weights.row] / lengths.mean())
        weights.data = idf[weights.col] * weights.data * (k1 + 1) / (weights.data + norm)
        return weights.tocsr()

    def idf(self, term: str) -> float:
        """Rarity weight of an analyzed term. Unknown terms count as the rarest ones."""
        column = self._vectorizer.vocabulary_.get(term)
        idf = self._tfidf.idf_
        return float(idf.max() if column is None else idf[column])

    def knows(self, word: str) -> bool:
        """True when every analyzed part of ``word`` occurs in the indexed notes."""
        return all(term in self._vectorizer.vocabulary_ for term in analyze(word))

    def search(
        self,
        question: str,
        patient_id: str,
        *,
        mode: str | None = None,
        expand_queries: bool | None = None,
        top_k: int | None = None,
    ) -> list[Chunk]:
        """Best chunks for one patient. Ties go to the most recent note.

        The patient filter is applied before ranking, so another patient's text can
        never be returned, whatever the question says.
        """
        rows = np.array(self._rows.get(patient_id, []), dtype=int)
        if not len(rows):
            return []
        mode = mode or self.cfg.mode
        use_expansion = self.cfg.expand_queries if expand_queries is None else expand_queries
        query = self._vectorizer.transform([expand(question) if use_expansion else question])

        rankings: list[np.ndarray] = []
        if mode in ("bm25", "hybrid"):
            rankings.append(np.asarray((self._bm25[rows] @ (query > 0).T).todense()).ravel())
        if mode in ("dense", "hybrid"):
            vector = normalize(self._svd.transform(self._tfidf.transform(query)))
            rankings.append(np.round(self._dense[rows] @ vector.ravel(), 6))
        recency = np.array([self.chunks[r].note_date.toordinal() for r in rows])
        fused = np.zeros(len(rows))
        for scores in rankings:
            order = np.lexsort((-recency, -scores))
            fused[order] += 1.0 / (self.cfg.rrf_k + 1 + np.arange(len(rows)))
        best = np.lexsort((-recency, -fused))[: top_k or self.cfg.top_k]
        return [self.chunks[rows[i]] for i in best]

    def has_patient(self, patient_id: str) -> bool:
        return patient_id in self._rows

    def patients(self) -> list[str]:
        return sorted(self._rows)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info("Indexed %d chunks for %d patients", len(self.chunks), len(self._rows))

    @staticmethod
    def load(path: Path) -> NoteIndex:
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; run `cnrag index` first")
        index = joblib.load(path)
        if not isinstance(index, NoteIndex):
            raise TypeError(f"{path} does not contain a NoteIndex")
        return index
