"""Verify claims in a JSONL file with either verifier.

Input lines: {"claim": str, "evidence": [str, ...], "label": "Supported"|"Refuted" (optional)}

    python verify.py lexical examples/demo_claims.jsonl      # fits on the file, cross-validated
    python verify.py nli examples/demo_claims.jsonl          # zero-shot, downloads the NLI model
"""
import argparse
import json

import numpy as np


def macro_f1(gold, pred):
    f1s = []
    for c in ("Supported", "Refuted"):
        tp = sum(g == p == c for g, p in zip(gold, pred))
        fp = sum(p == c and g != c for g, p in zip(gold, pred))
        fn = sum(g == c and p != c for g, p in zip(gold, pred))
        f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
    return float(np.mean(f1s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method", choices=["lexical", "nli"])
    ap.add_argument("path")
    ap.add_argument("--folds", type=int, default=4)
    a = ap.parse_args()
    data = [json.loads(l) for l in open(a.path, encoding="utf-8") if l.strip()]

    if a.method == "lexical":
        from claimcheck.lexical import LexicalVerifier

        idx = np.random.default_rng(0).permutation(len(data))
        pred = [None] * len(data)
        for f in range(a.folds):  # k-fold so every claim is predicted by a model that never saw it
            test = idx[f :: a.folds]
            train = [data[i] for i in idx if i not in set(test)]
            v = LexicalVerifier().fit(train)
            for i, p in zip(test, v.predict([data[i] for i in test])):
                pred[i] = p
        print("feature weights (last fold):", v.explain())
    else:
        from claimcheck.nli import NLIVerifier

        v = NLIVerifier()
        pred = []
        for d in data:
            r = v.verify(d["claim"], d["evidence"])
            pred.append(r["label"])
            print(f"{r['label']:<10} ent={r['entailment']:.2f} con={r['contradiction']:.2f} | {d['claim']}")

    if all("label" in d for d in data):
        gold = [d["label"] for d in data]
        acc = np.mean([g == p for g, p in zip(gold, pred)])
        print(f"\n{a.method}: accuracy {acc:.3f}, macro-F1 {macro_f1(gold, pred):.3f} on {len(data)} claims")


if __name__ == "__main__":
    main()
