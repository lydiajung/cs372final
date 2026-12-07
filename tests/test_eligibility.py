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


# --- patient extraction (step 4) ---

from src.eligibility.extraction import (build_messages as build_extraction_messages, count_condition_matches,
                                        normalize, parse_json, score_extractions)


def test_parse_json_handles_fences_and_extra_text():
    assert parse_json('```json\n{"age": 45, "sex": "male"}\n```') == {"age": 45, "sex": "male"}
    assert parse_json('Here you go: {"age": 3} Hope it helps') == {"age": 3}
    assert parse_json("no json here") is None
    assert parse_json('{"age": 45,') is None


def test_normalize_cleans_messy_values():
    out = normalize({"age": "45 years", "gender": "Man", "conditions": "Hypertension; type 2 diabetes"})
    assert out == {"age": 45, "sex": "male", "conditions": ["hypertension", "type 2 diabetes"]}
    assert normalize(None) == {"age": None, "sex": "unknown", "conditions": []}


def test_condition_matching_is_lenient_but_one_to_one():
    assert count_condition_matches(["anaplastic astrocytoma"], ["astrocytoma"]) == 1
    assert count_condition_matches(["hypertension"], ["hypertension", "hypertension crisis"]) == 1
    assert count_condition_matches(["flu"], ["influenza"]) == 0


def test_score_extractions():
    gold = [{"age": 45, "sex": "male", "conditions": ["hypertension", "asthma"]}]
    pred = [{"age": 45, "sex": "female", "conditions": ["hypertension", "fever"]}]
    m = score_extractions(pred, gold)
    assert m["age_accuracy"] == 1.0 and m["sex_accuracy"] == 0.0
    assert m["conditions_precision"] == 0.5 and m["conditions_recall"] == 0.5


def test_three_extraction_designs_exist_and_differ():
    designs = [build_extraction_messages("note", d)[1]["content"] for d in ("minimal", "schema", "schema_example")]
    assert len(set(designs)) == 3 and "Example note" in designs[2]


def test_nested_condition_objects_keep_only_the_name():
    raw = {"conditions": [{"condition": "COPD (chronic obstructive pulmonary disease)", "duration": "2 years"},
                          {"condition_name": "BPH", "medication": "flomax"}, "asthma"]}
    assert normalize(raw)["conditions"] == ["copd (chronic obstructive pulmonary disease)", "bph", "asthma"]


def test_full_names_design_replaces_the_short_names_rule():
    text = build_extraction_messages("note", "schema_full_names")[1]["content"]
    assert "expand abbreviations" in text and "Use short names" not in text


# --- few-shot and chain-of-thought (in-context learning) ---

from src.eligibility.few_shot import CoTScorer, build_few_shot_messages
from src.eligibility.zero_shot import LabelScorer

_TRIAL = {"title": "T", "conditions": "C", "eligibility": "Inclusion: adults"}


def test_few_shot_messages_alternate_examples_then_question():
    examples = [{"patient": f"p{i}", "trial": _TRIAL, "label": lab}
                for i, lab in enumerate(["eligible", "excluded", "not_relevant"])]
    messages = build_few_shot_messages("REAL PATIENT", _TRIAL, examples)
    assert [m["role"] for m in messages] == ["system"] + ["user", "assistant"] * 3 + ["user"]
    assert [m["content"] for m in messages[2:7:2]] == ["eligible", "excluded", "not_relevant"]
    assert "REAL PATIENT" in messages[-1]["content"]


class _FakeLLM:
    """Stands in for LocalLLM so scorers can be tested without a model."""
    def __init__(self):
        self.scored_messages = None

    def chat(self, messages, max_new_tokens=64):
        return "The patient has asthma; the trial studies asthma."

    def score_options(self, messages, options):
        self.scored_messages = messages
        return {"eligible": -0.5, "excluded": -1.5, "not_relevant": -3.0}


def test_label_scorer_returns_probabilities_that_sum_to_one():
    out = LabelScorer(_FakeLLM()).predict("patient", _TRIAL)
    assert abs(sum(out["probs"].values()) - 1) < 1e-9 and out["reasoning"] is None
    assert max(out["probs"], key=out["probs"].get) == "eligible"


def test_cot_scorer_scores_the_label_after_its_reasoning():
    llm = _FakeLLM()
    out = CoTScorer(llm).predict("patient", _TRIAL)
    assert out["reasoning"].startswith("The patient has asthma")
    roles = [m["role"] for m in llm.scored_messages]
    assert roles == ["system", "user", "assistant", "user"]          # reasoning is in the conversation
    assert "Think step by step" in llm.scored_messages[1]["content"]


# --- LoRA fine-tuning data (tokenizer only, no model) ---

def test_encode_example_masks_the_prompt_and_trains_only_on_the_label():
    from transformers import AutoTokenizer
    from src.eligibility.lora import IGNORE_INDEX, encode_example, make_collate_fn
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    ex = encode_example(tok, "A 45-year-old man with asthma.", _TRIAL, "excluded", max_length=2048)
    trained = [t for t, lab in zip(ex["input_ids"], ex["labels"]) if lab != IGNORE_INDEX]
    assert tok.decode(trained) == "excluded"                      # loss only on the answer
    assert ex["input_ids"][:len(ex["prompt_ids"])] == ex["prompt_ids"]
    assert encode_example(tok, "x" * 20000, _TRIAL, "eligible", max_length=512) is None   # too long -> skipped

    short = encode_example(tok, "Short.", _TRIAL, "eligible", max_length=2048)
    batch = make_collate_fn(tok.eos_token_id)([ex, short])
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape
    assert batch["attention_mask"][1].sum().item() == len(short["input_ids"])   # padding is masked


def test_history_can_be_rebuilt_from_a_training_log():
    from src.eligibility.lora import history_from_log
    log = ("Training: 1200 examples ...\n"
           "  step 15/150  train_loss 1.234  val_loss 0.987  val_acc 0.456  lr 1.99e-04  (3.2 min)\n"
           "some other line\n"
           "  step 30/150  train_loss 0.800  val_loss 0.900  val_acc 0.500  lr 1.90e-04  (6.5 min)\n")
    h = history_from_log(log)
    assert [r["step"] for r in h] == [15, 30]
    assert h[0]["val_accuracy"] == 0.456 and h[1]["lr"] == 1.9e-04 and h[1]["minutes"] == 6.5


# --- end-to-end re-ranking ---

def test_rerank_by_expected_gain_puts_likely_eligible_first():
    from src.eligibility.end_to_end import rerank_by_eligibility
    scored = pd.DataFrame({"topic_id": ["1"] * 3, "nct_id": ["A", "B", "C"], "score": [3, 2, 1], "rank": [1, 2, 3],
                           "p_eligible": [0.1, 0.8, 0.3], "p_excluded": [0.1, 0.1, 0.6], "p_not_relevant": [0.8, 0.1, 0.1]})
    out = rerank_by_eligibility(scored)
    # expected gains: A = 0.3, B = 1.7, C = 1.2
    assert out.sort_values("rank")["nct_id"].tolist() == ["B", "C", "A"]


def test_metrics_table_eligible_only_ignores_excluded():
    from src.eligibility.end_to_end import metrics_table
    qrels = pd.DataFrame({"topic_id": ["1", "1"], "nct_id": ["A", "B"], "label": [1, 2]})
    run = pd.DataFrame({"topic_id": ["1", "1"], "nct_id": ["A", "B"], "score": [2, 1], "rank": [1, 2]})
    t = metrics_table({"r": run}, qrels, k=1)
    assert t.loc["r", "P@1"] == 1.0              # A is relevant (excluded counts) ...
    assert t.loc["r", "eligible P@1"] == 0.0     # ... but not eligible


def test_oracle_rerank_orders_by_true_label():
    from src.eligibility.end_to_end import oracle_rerank
    cands = pd.DataFrame({"topic_id": ["1"] * 3, "nct_id": ["A", "B", "C"], "score": [3, 2, 1], "rank": [1, 2, 3]})
    qrels = pd.DataFrame({"topic_id": ["1", "1"], "nct_id": ["B", "C"], "label": [1, 2]})
    assert oracle_rerank(cands, qrels)["nct_id"].tolist() == ["C", "B", "A"]   # A unjudged = 0
