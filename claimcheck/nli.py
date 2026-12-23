"""Neural verifier: score (evidence, claim) pairs with a pretrained NLI cross-encoder.

Each evidence passage is a premise and the claim is the hypothesis. The claim is Supported if
some passage entails it more strongly than any passage contradicts it. A pair budget keeps
the cost bounded when a claim comes with many passages.
"""
from __future__ import annotations

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .select import select

DEFAULT_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


class NLIVerifier:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None, budget: int = 7):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.ent, self.con = labels["entailment"], labels["contradiction"]
        self.budget = budget

    @torch.no_grad()
    def scores(self, premises: list[str], hypothesis: str) -> torch.Tensor:
        enc = self.tok(premises, [hypothesis] * len(premises), truncation=True, padding=True,
                       max_length=512, return_tensors="pt").to(self.device)
        return self.model(**enc).logits.softmax(-1).cpu()  # (n, 3)

    def verify(self, claim: str, evidence: list[str], margin: float = 0.0) -> dict:
        if len(evidence) > self.budget:  # keep the passages that best cover the claim
            evidence = [evidence[i] for i in select(claim, evidence, k=self.budget)]
        p = self.scores(evidence, claim)
        ent, con = p[:, self.ent].max().item(), p[:, self.con].max().item()
        label = "Supported" if ent - con > margin else "Refuted"
        return {"label": label, "entailment": round(ent, 4), "contradiction": round(con, 4),
                "pairs_scored": len(evidence)}
