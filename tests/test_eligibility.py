"""Fast unit tests for the eligibility package (no model download needed).

AI attribution: this file was generated with the help of Claude Code (Claude Opus 5.5)
and then reviewed by the eligibility owner. See ATTRIBUTION.md.

Run with:  python -m pytest tests/ -q
"""

import pandas as pd

from src.eligibility.data import sample_pairs
from src.eligibility.evaluate import compute_metrics, majority_baseline
from src.eligibility.zero_shot import MAX_CRITERIA_CHARS, build_messages, parse_label


def test_parse_label_plain_answers():
    assert parse_label("eligible") == "eligible"
    assert parse_label("Excluded.") == "excluded"
    assert parse_label("not_relevant") == "not_relevant"
    assert parse_label("Not relevant") == "not_relevant"


def test_parse_label_negations_are_not_eligible():
    assert parse_label("The patient is not eligible.") == "excluded"
    assert parse_label("ineligible due to age") == "excluded"


def test_parse_label_first_label_wins():
    assert parse_label("eligible, although some criteria may be excluded") == "eligible"


def test_parse_label_unparseable():
    assert parse_label("I cannot determine this.") is None


def test_build_messages_includes_patient_and_truncates():
    trial = {"title": "T", "conditions": "C", "eligibility": "x" * (MAX_CRITERIA_CHARS + 500)}
    messages = build_messages("A 45-year-old man", trial)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "A 45-year-old man" in messages[1]["content"]
    assert "[criteria truncated]" in messages[1]["content"]


def test_sample_pairs_balanced_and_reproducible():
    qrels = pd.DataFrame({"topic_id": [str(i) for i in range(30)],
                          "nct_id": [f"NCT{i}" for i in range(30)],
                          "label": [0] * 20 + [1] * 5 + [2] * 5})
    a, b = sample_pairs(qrels, 4, seed=1), sample_pairs(qrels, 4, seed=1)
    assert a.equals(b)
    assert a["label"].value_counts().to_dict() == {0: 4, 1: 4, 2: 4}


def test_metrics_and_majority_baseline():
    y_true = ["eligible", "excluded", "not_relevant", "eligible"]
    perfect = compute_metrics(y_true, y_true)
    assert perfect["accuracy"] == 1.0 and perfect["macro_f1"] == 1.0
    baseline = majority_baseline(y_true, ["not_relevant", "not_relevant", "eligible"])
    assert baseline == ["not_relevant"] * 4


# --- calibration (iteration 2) ---

from src.eligibility.calibration import argmax_label, calibrate, fit_prior


def test_fit_prior_is_the_average():
    rows = [{"a": 0.8, "b": 0.2}, {"a": 0.6, "b": 0.4}]
    prior = fit_prior(rows)
    assert abs(prior["a"] - 0.7) < 1e-9 and abs(prior["b"] - 0.3) < 1e-9


def test_calibration_removes_a_constant_bias():
    # The model always prefers "excluded"; this pair leans to "eligible" more than usual.
    prior = {"eligible": 0.1, "excluded": 0.8, "not_relevant": 0.1}
    probs = {"eligible": 0.3, "excluded": 0.65, "not_relevant": 0.05}
    assert argmax_label(probs) == "excluded"                     # raw: bias wins
    calibrated = calibrate(probs, prior)
    assert argmax_label(calibrated) == "eligible"                # calibrated: the signal wins
    assert abs(sum(calibrated.values()) - 1) < 1e-9


def test_calibration_with_uniform_prior_changes_nothing():
    probs = {"eligible": 0.2, "excluded": 0.5, "not_relevant": 0.3}
    uniform = {k: 1 / 3 for k in probs}
    assert all(abs(calibrate(probs, uniform)[k] - probs[k]) < 1e-9 for k in probs)
