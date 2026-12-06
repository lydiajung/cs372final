"""Metrics for eligibility classification.

AI attribution: this file was generated with the help of Claude Code (Claude Opus 5.5)
and then reviewed and tested by the eligibility owner. See ATTRIBUTION.md.

We report three metrics because each catches a different failure:
- accuracy:  overall fraction correct (misleading if classes are imbalanced)
- macro-F1:  average F1 over classes, so rare classes count equally
- confusion matrix: shows *which* labels get confused (e.g. excluded vs eligible)
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .data import LABEL_NAMES

LABEL_ORDER = [LABEL_NAMES[i] for i in sorted(LABEL_NAMES)]  # not_relevant, excluded, eligible


def compute_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    """Return accuracy, macro-F1, per-class F1 and a labeled confusion matrix."""
    per_class = f1_score(y_true, y_pred, labels=LABEL_ORDER, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=LABEL_ORDER)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=LABEL_ORDER, average="macro", zero_division=0),
        "f1_per_class": dict(zip(LABEL_ORDER, per_class)),
        "confusion_matrix": pd.DataFrame(
            cm,
            index=[f"true_{l}" for l in LABEL_ORDER],
            columns=[f"pred_{l}" for l in LABEL_ORDER],
        ),
    }


def majority_baseline(y_true: list[str], train_labels: list[str]) -> list[str]:
    """Predict the most common training label for every example.

    Any real model must beat this to show it learned something.
    """
    most_common = pd.Series(train_labels).mode()[0]
    return [most_common] * len(y_true)


def format_metrics(name: str, metrics: dict) -> str:
    f1s = ", ".join(f"{k}={v:.2f}" for k, v in metrics["f1_per_class"].items())
    return (f"{name}: accuracy={metrics['accuracy']:.3f}  macro-F1={metrics['macro_f1']:.3f}\n"
            f"  per-class F1: {f1s}\n{metrics['confusion_matrix'].to_string()}")
