# LLM Fact-Checking with NLI and Question Decomposition

Verifies a claim against evidence passages in two ways: an interpretable lexical model and a
pretrained NLI cross-encoder.

```
claimcheck/text.py       tokenization, stemming, numbers, negation, IDF
claimcheck/lexical.py    overlap + number/negation-mismatch features -> logistic regression
claimcheck/select.py     IDF-weighted greedy coverage to pick the most useful evidence
claimcheck/nli.py        DeBERTa-v3 NLI verifier with a pair budget
verify.py                run either verifier on a JSONL file and report accuracy / macro-F1
examples/demo_claims.jsonl  16 hand-written claims (supported vs. refuted look-alikes)
```

```bash
pip install -r requirements.txt
python verify.py lexical examples/demo_claims.jsonl   # 4-fold cross-validated
python verify.py nli examples/demo_claims.jsonl       # zero-shot, downloads the NLI model
python -m pytest -q
```

On the demo set the lexical verifier reaches 0.81 accuracy / 0.81 macro-F1 (4-fold), and its
largest learned weights are the number-mismatch and negation-mismatch features, which is
exactly the failure mode that plain word overlap misses.

> This code is an independent implementation written for this portfolio. It is separate from my graded course submission: it uses its own synthetic or public data and its own design, and contains no course starter code, datasets or handouts.

## Background: the coursework version

I first built this as graded coursework in the UT Austin M.S. in Artificial Intelligence. Results in this section come from that version; its code stays private as the course requires.

Automated fact verification for real-world claims from the AVeriTeC benchmark: given
question-answer evidence, decide whether a claim is supported or refuted.

### Results (260-claim development set)

| Method | Metric | Score |
| --- | --- | --- |
| Word-overlap classifier (non-neural) | Macro-F1 | **0.723** (target 0.63) |
| Question decomposition | F1 | **0.828** (106 of 128 required questions) |

### Approach

- **Lexical baseline**: stemming, stopwords, claim-word recall, and number, year and negation
  features, so a changed number or a flipped relation is caught even when most words overlap.
- **Textual entailment**: a pretrained DeBERTa-v3 natural language inference (NLI) model scores
  each verification question joined with its answer (a bare "Yes" or "0.6%" means nothing on
  its own), under a budget of 7 premise-claim pairs per claim; entailment and contradiction
  scores are combined into a verdict.
- **Question decomposition**: ranks candidate verification questions by IDF-weighted overlap
  with the claim's words, years, numbers and clauses, and picks the two that together cover it.

### Tech

Python, PyTorch, Hugging Face Transformers, DeBERTa-v3 (NLI), NumPy.

## License

MIT, see `LICENSE`.
