import json
from pathlib import Path

from claimcheck.lexical import LexicalVerifier, featurize
from claimcheck.select import select
from claimcheck.text import content_words, has_negation, numbers

DATA = [json.loads(l) for l in open(Path(__file__).parents[1] / "examples/demo_claims.jsonl")]


def test_text_helpers():
    assert numbers("rose 12% to 8,849 m") == {"12", "8849"}
    assert has_negation("did not approve") and not has_negation("approved")
    assert content_words("Revenue increased") == content_words("revenue increases")


def test_number_conflict_feature():
    f_ok = featurize("built in 1889", ["finished in 1889"])
    f_bad = featurize("built in 1925", ["finished in 1889"])
    assert f_bad[4] == 1.0 and f_ok[4] == 0.0


def test_verifier_learns_demo_set():
    v = LexicalVerifier().fit(DATA)
    acc = sum(p == d["label"] for p, d in zip(v.predict(DATA), DATA)) / len(DATA)
    assert acc >= 0.8


def test_select_prefers_covering_rare_terms():
    claim = "Marie Curie won the Nobel Prize in 1911"
    cands = ["She was a scientist.", "Curie received the Nobel Prize in Chemistry in 1911.", "Prizes are awarded."]
    assert select(claim, cands, k=1) == [1]
