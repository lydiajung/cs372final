"""Tests for the TrialMatch demo pipeline, with fake models (no GPU, no downloads).

Written with AI assistance; see ATTRIBUTION.md.
"""

import pytest

from src.app.pipeline import TrialMatchPipeline


class FakeRetriever:
    def search(self, text, k=10):
        return [{"nct_id": f"NCT{i}", "title": f"Trial {i}", "rank": i} for i in range(1, k + 1)][:3]


class FakeScorer:
    # NCT3 (retrieved last) is the one the eligibility model likes best.
    PROBS = {"NCT1": (0.1, 0.1, 0.8), "NCT2": (0.2, 0.6, 0.2), "NCT3": (0.7, 0.2, 0.1)}

    def predict(self, patient, trial):
        e, x, n = self.PROBS[trial["nct_id"]]
        return {"probs": {"eligible": e, "excluded": x, "not_relevant": n}}


def test_pipeline_reranks_by_expected_gain_and_labels_trials():
    result = TrialMatchPipeline(FakeRetriever(), FakeScorer()).run("A 60-year-old man", k=2)
    trials = result["trials"]
    assert [t["nct_id"] for t in trials] == ["NCT3", "NCT2"]      # gains 1.6, 1.0 (NCT1: 0.3)
    assert [t["rank"] for t in trials] == [1, 2]
    assert trials[0]["retrieval_rank"] == 3
    assert trials[0]["label"] == "eligible" and trials[1]["label"] == "excluded"
    assert result["summary"] is None                                 # no extractor model given


def test_pipeline_rejects_empty_input():
    with pytest.raises(ValueError):
        TrialMatchPipeline(FakeRetriever(), FakeScorer()).run("   ")


def test_results_table_rows():
    from src.app.app import results_table
    result = TrialMatchPipeline(FakeRetriever(), FakeScorer()).run("patient", k=1)
    row = results_table(result["trials"])[0]
    assert row[0] == 1 and "Likely eligible" in row[1] and row[2] == "70%" and row[3] == "NCT3"


def test_trial_details_show_criteria_as_text_not_code():
    from src.app.app import trial_markdown
    trial = {"nct_id": "NCT1", "title": "T", "conditions": "",
             "eligibility": "    Inclusion Criteria:\n\n      -  18 years of age",
             "probs": {"eligible": 0.68, "excluded": 0.31, "not_relevant": 0.01}}
    text = trial_markdown(trial)
    assert "\nInclusion Criteria:" in text and "\n-  18 years of age" in text   # no leading spaces
    assert "conditions: not listed" in text and "eligible 68%" in text
