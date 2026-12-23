"""Light text normalization shared by the lexical verifier and evidence selection."""
from __future__ import annotations

import math
import re
from collections import Counter

STOPWORDS = set("""a an the of to in on at for by with from and or but is are was were be been being
this that these those it its as into than then there their they he she his her we our you your i
has have had do does did not no will would can could should may might also about over under""".split())
NEGATIONS = {"not", "no", "never", "none", "nobody", "nothing", "neither", "nor", "without", "n't"}
TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[a-z]+)?|\d+(?:[.,]\d+)*%?")


def tokens(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def stem(w: str) -> str:
    """Tiny suffix stripper: good enough to match 'increased' with 'increase'."""
    for suf in ("ingly", "edly", "ing", "ed", "es", "s", "ly"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def content_words(text: str) -> list[str]:
    return [stem(t) for t in tokens(text) if t not in STOPWORDS and not t[0].isdigit()]


def numbers(text: str) -> set[str]:
    return {t.replace(",", "").rstrip("%") for t in tokens(text) if t[0].isdigit()}


def has_negation(text: str) -> bool:
    low = text.lower()
    return any(t in NEGATIONS for t in tokens(low)) or "n't" in low


class IDF:
    def __init__(self, docs: list[str]):
        df = Counter()
        for d in docs:
            df.update(set(content_words(d)))
        self.n = len(docs)
        self.idf = {w: math.log((1 + self.n) / (1 + c)) + 1 for w, c in df.items()}

    def __call__(self, w: str) -> float:
        return self.idf.get(w, math.log(1 + self.n) + 1)
