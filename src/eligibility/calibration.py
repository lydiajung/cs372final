"""Correct a model's constant bias toward some labels ("label bias").

AI attribution: this file was generated with Claude Code (Claude Opus 5.5)
and then reviewed and tested by the eligibility owner. See ATTRIBUTION.md.

The problem: our zero-shot models prefer one label for almost every pair
(0.5B: "eligible", 1.5B: "excluded"), no matter what the patient looks like.

The fix, following "Calibrate Before Use" (Zhao et al., ICML 2021):
1. On development data (TREC 2021), average the model's label probabilities.
   That average is the model's built-in preference, e.g.
       prior = {eligible: 0.10, excluded: 0.85, not_relevant: 0.05}
2. On test data (TREC 2022), divide each probability by the prior and
   renormalize. A label now wins only if the model likes it *more than usual*
   for this particular pair.

Zhao et al. estimate the prior from a content-free input such as "N/A"; we
estimate it from real 2021 pairs instead, which uses the same development data
we would use for any other tuning. 2022 is never used to fit anything.
"""

from __future__ import annotations


def fit_prior(prob_rows: list[dict[str, float]]) -> dict[str, float]:
    """Average the label probabilities over the development pairs."""
    labels = prob_rows[0].keys()
    return {label: sum(row[label] for row in prob_rows) / len(prob_rows) for label in labels}


def calibrate(probs: dict[str, float], prior: dict[str, float]) -> dict[str, float]:
    """Divide by the prior and renormalize so the result sums to 1."""
    adjusted = {label: probs[label] / prior[label] for label in probs}
    total = sum(adjusted.values())
    return {label: value / total for label, value in adjusted.items()}


def argmax_label(probs: dict[str, float]) -> str:
    """The label with the highest probability."""
    return max(probs, key=probs.get)
