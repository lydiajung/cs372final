"""Label scoring with calibration, for zero-shot, few-shot or chain-of-thought prompts.

Written with AI assistance; see ATTRIBUTION.md.

Steps (identical for every prompt, so the comparison is controlled):
1. Score a balanced sample of TREC 2021 pairs (development set) and average the
   label probabilities -> the model's label prior for this prompt.
2. Score a balanced sample of TREC 2022 pairs (test set).
3. Report 2022 metrics for: majority baseline, raw scores, calibrated scores.

Examples (GPU):
    python -m src.eligibility.run_label_scoring --prompt zero_shot --n-per-label 50 --model Qwen/Qwen2.5-1.5B-Instruct
    python -m src.eligibility.run_label_scoring --prompt few_shot  --n-per-label 50 --model Qwen/Qwen2.5-1.5B-Instruct
    python -m src.eligibility.run_label_scoring --prompt cot       --n-per-label 50 --dev-n-per-label 30 --model Qwen/Qwen2.5-1.5B-Instruct
"""

from __future__ import annotations

import argparse
import time
from functools import partial

import pandas as pd

from .calibration import argmax_label, calibrate, fit_prior
from .data import DATA_DIR, load_eval_set, load_qrels
from .evaluate import compute_metrics, format_metrics, majority_baseline
from .few_shot import CoTScorer, build_few_shot_messages, example_pairs, select_examples
from .llm import DEFAULT_MODEL, LocalLLM
from .zero_shot import LABEL_OPTIONS, LabelScorer

PROMPTS = ("zero_shot", "few_shot", "cot")


def make_scorer(prompt: str, llm, source: str):
    """Return (scorer, example pairs to keep out of the calibration set)."""
    if prompt == "zero_shot":
        return LabelScorer(llm), None
    if prompt == "few_shot":
        examples = select_examples(source=source)
        print("Few-shot examples (TREC 2021):",
              ", ".join(f"{e['label']}=topic {e['topic_id']}/{e['nct_id']}" for e in examples))
        return LabelScorer(llm, partial(build_few_shot_messages, examples=examples)), example_pairs(examples)
    if prompt == "cot":
        return CoTScorer(llm), None
    raise ValueError(prompt)


def score_pairs(scorer, topics: dict, pairs: pd.DataFrame, trials: dict, name: str) -> pd.DataFrame:
    """Add one probability column per label (p_eligible, ...), the reasoning
    (chain-of-thought only) and timing to `pairs`."""
    rows = []
    for i, pair in pairs.iterrows():
        start = time.time()
        result = scorer.predict(topics[pair.topic_id], trials[pair.nct_id])
        rows.append({**pair.to_dict(), **{f"p_{k}": v for k, v in result["probs"].items()},
                     "reasoning": result["reasoning"], "seconds": time.time() - start})
        if (i + 1) % 10 == 0 or i + 1 == len(pairs):
            print(f"  {name}: scored {i + 1}/{len(pairs)}")
    return pd.DataFrame(rows)


def probs_of(row: pd.Series) -> dict[str, float]:
    """Read the three label probabilities from one row of saved scores."""
    return {label: row[f"p_{label}"] for label in LABEL_OPTIONS}


def main():
    """Score test pairs with the chosen prompt, fit the calibration prior on
    2021 pairs, and report raw and calibrated metrics."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompt", default="zero_shot", choices=PROMPTS)
    parser.add_argument("--n-per-label", type=int, default=10, help="test pairs per label (2022)")
    parser.add_argument("--dev-n-per-label", type=int, default=None,
                        help="development pairs per label (2021) for calibration; default = --n-per-label")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--source", default="api", choices=["api", "ir_datasets"])
    args = parser.parse_args()
    dev_n = args.dev_n_per_label or args.n_per_label

    scorer, used_as_examples = make_scorer(args.prompt, LocalLLM(args.model), args.source)

    # 1. Development set (2021): fit the label prior for this prompt.
    dev_topics, dev_pairs, dev_trials = load_eval_set(2021, dev_n, args.seed, args.source)
    if used_as_examples is not None:   # never calibrate on a pair the model saw as an example
        key = ["topic_id", "nct_id"]
        dev_pairs = dev_pairs.merge(used_as_examples, on=key, how="left", indicator=True)
        dev_pairs = dev_pairs[dev_pairs["_merge"] == "left_only"].drop(columns="_merge").reset_index(drop=True)
    dev = score_pairs(scorer, dev_topics, dev_pairs, dev_trials, name="2021 dev")
    prior = fit_prior([probs_of(row) for _, row in dev.iterrows()])
    print("\nLabel prior from 2021 (the model's built-in preference):", {k: round(v, 3) for k, v in prior.items()})

    # 2. Test set (2022): raw and calibrated predictions.
    test = score_pairs(scorer, *load_eval_set(2022, args.n_per_label, args.seed, args.source), name="2022 test")
    test["pred_raw"] = [argmax_label(probs_of(row)) for _, row in test.iterrows()]
    test["pred_calibrated"] = [argmax_label(calibrate(probs_of(row), prior)) for _, row in test.iterrows()]

    # 3. Report.
    y_true = test["label_name"].tolist()
    train_labels = load_qrels(2021)["label_name"].tolist()
    print()
    print(format_metrics("Majority baseline", compute_metrics(y_true, majority_baseline(y_true, train_labels))))
    print()
    print(format_metrics(f"{args.prompt} (raw)", compute_metrics(y_true, test["pred_raw"].tolist())))
    print()
    print(format_metrics(f"{args.prompt} (calibrated)", compute_metrics(y_true, test["pred_calibrated"].tolist())))
    print(f"\nmean seconds/pair: {test['seconds'].mean():.2f}")

    # 4. Save test predictions (with probabilities and reasoning) for error analysis.
    out_dir = DATA_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_tag = args.model.split("/")[-1]
    out_path = out_dir / f"label_scoring_{args.prompt}_{model_tag}_2022_n{args.n_per_label}_s{args.seed}.csv"
    test.to_csv(out_path, index=False)
    print(f"Saved predictions to {out_path.relative_to(DATA_DIR.parent)}")


if __name__ == "__main__":
    main()
