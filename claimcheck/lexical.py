"""A non-neural verifier: interpretable overlap features + logistic regression.

Overlap alone is fooled by evidence that repeats the claim's words but changes one number or
adds a negation, so the features also flag number and negation mismatches.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from .text import IDF, content_words, has_negation, numbers

FEATURES = ["claim_recall", "idf_recall", "evidence_precision", "numbers_missing",
            "numbers_conflict", "negation_mismatch", "bias"]


def featurize(claim: str, evidence: list[str], idf: IDF | None = None) -> np.ndarray:
    ev = " ".join(evidence)
    c, e = content_words(claim), set(content_words(ev))
    cset = set(c)
    recall = len(cset & e) / max(1, len(cset))
    if idf:
        tot = sum(idf(w) for w in cset)
        idf_recall = sum(idf(w) for w in cset & e) / tot if tot else 0.0
    else:
        idf_recall = recall
    precision = len(cset & e) / max(1, len(e))
    cn, en = numbers(claim), numbers(ev)
    missing = len(cn - en) / max(1, len(cn)) if cn else 0.0
    conflict = float(bool(cn) and bool(en) and not (cn & en))
    neg = float(has_negation(claim) != has_negation(ev))
    return np.array([recall, idf_recall, precision, missing, conflict, neg, 1.0])


class LexicalVerifier:
    """fit(examples) where each example is {"claim", "evidence": [...], "label": "Supported"/"Refuted"}."""

    def __init__(self, C: float = 1.0):
        self.clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000)
        self.idf = None

    def _X(self, examples):
        return np.stack([featurize(e["claim"], e["evidence"], self.idf) for e in examples])

    def fit(self, examples):
        self.idf = IDF([e["claim"] for e in examples] + [s for e in examples for s in e["evidence"]])
        y = np.array([e["label"] == "Supported" for e in examples], dtype=int)
        self.clf.fit(self._X(examples), y)
        return self

    def predict_proba(self, examples) -> np.ndarray:
        return self.clf.predict_proba(self._X(examples))[:, 1]

    def predict(self, examples) -> list[str]:
        return ["Supported" if p >= 0.5 else "Refuted" for p in self.predict_proba(examples)]

    def explain(self) -> dict:
        return dict(zip(FEATURES, self.clf.coef_[0].round(3).tolist()))
