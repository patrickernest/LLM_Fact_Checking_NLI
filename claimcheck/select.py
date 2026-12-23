"""Pick the evidence (or verification questions) that best cover a claim.

Greedy set cover weighted by IDF: rare words like names, places and years matter more than
common ones, and each pick should cover parts of the claim the earlier picks missed.
"""
from __future__ import annotations

from .text import IDF, content_words, numbers


def select(claim: str, candidates: list[str], k: int = 2, idf: IDF | None = None) -> list[int]:
    idf = idf or IDF(candidates + [claim])
    target = set(content_words(claim)) | numbers(claim)
    covered: set[str] = set()
    chosen: list[int] = []
    cand_terms = [set(content_words(c)) | numbers(c) for c in candidates]
    for _ in range(min(k, len(candidates))):
        def gain(i):
            new = (cand_terms[i] & target) - covered
            return sum(idf(w) for w in new), -len(candidates[i])  # tie-break: shorter wins
        best = max((i for i in range(len(candidates)) if i not in chosen), key=gain)
        chosen.append(best)
        covered |= cand_terms[best] & target
    return chosen
