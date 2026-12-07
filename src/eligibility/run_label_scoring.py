"""Zero-shot label scoring, with and without calibration (iteration 2).

AI attribution: this file was generated with Claude Code (Claude Opus 5.5)
and then reviewed and tested by the eligibility owner. See ATTRIBUTION.md.

Steps:
1. Score a balanced sample of TREC 2021 pairs (development set) and average the
   label probabilities -> the model's label prior.
2. Score a balanced sample of TREC 2022 pairs (test set).
3. Report 2022 metrics for: majority baseline, raw scores, calibrated scores.

Example (laptop, quick check):
    python -m src.eligibility.run_label_scoring --n-per-label 10

Example (GPU, same 150 test pairs as the generation run):
    python -m src.eligibility.run_label_scoring --n-per-label 50 --model Qwen/Qwen2.5-1.5B-Instruct
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from .calibration import argmax_label, calibrate, fit_prior
from .data import DATA_DIR, load_eval_set, load_qrels
from .evaluate import compute_metrics, format_metrics, majority_baseline
from .llm import DEFAULT_MODEL, LocalLLM
from .zero_shot import ZeroShotScorer


def score_pairs(scorer: ZeroShotScorer, topics: dict, pairs: pd.DataFrame, trials: dict,
                name: str) -> pd.DataFrame:
    """Add one probability column per label (p_eligible, ...) and timing to `pairs`."""
    rows = []
    for i, pair in pairs.iterrows():
        start = time.time()
        probs = scorer.predict_proba(topics[pair.topic_id], trials[pair.nct_id])
        rows.append({**pair.to_dict(), **{f"p_{k}": v for k, v in probs.items()},
                     "seconds": time.time() - start})
        if (i + 1) % 10 == 0 or i + 1 == len(pairs):
            print(f"  {name}: scored {i + 1}/{len(pairs)}")
    return pd.DataFrame(rows)


def probs_of(row: pd.Series, labels: list[str]) -> dict[str, float]:
    return {label: row[f"p_{label}"] for label in labels}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-per-label", type=int, default=10, help="test pairs per label (2022)")
    parser.add_argument("--dev-n-per-label", type=int, default=None,
                        help="development pairs per label (2021) for calibration; default = --n-per-label")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--source", default="api", choices=["api", "ir_datasets"])
    args = parser.parse_args()
    dev_n = args.dev_n_per_label or args.n_per_label

    scorer = ZeroShotScorer(LocalLLM(args.model))
    labels = ["eligible", "excluded", "not_relevant"]

    # 1. Development set (2021): fit the label prior.
    dev = score_pairs(scorer, *load_eval_set(2021, dev_n, args.seed, args.source), name="2021 dev")
    prior = fit_prior([probs_of(row, labels) for _, row in dev.iterrows()])
    print("\nLabel prior from 2021 (the model's built-in preference):",
          {k: round(v, 3) for k, v in prior.items()})

    # 2. Test set (2022): raw and calibrated predictions.
    test = score_pairs(scorer, *load_eval_set(2022, args.n_per_label, args.seed, args.source), name="2022 test")
    test["pred_raw"] = [argmax_label(probs_of(row, labels)) for _, row in test.iterrows()]
    test["pred_calibrated"] = [argmax_label(calibrate(probs_of(row, labels), prior)) for _, row in test.iterrows()]

    # 3. Report.
    y_true = test["label_name"].tolist()
    train_labels = load_qrels(2021)["label_name"].tolist()
    print()
    print(format_metrics("Majority baseline", compute_metrics(y_true, majority_baseline(y_true, train_labels))))
    print()
    print(format_metrics("Label scoring (raw)", compute_metrics(y_true, test["pred_raw"].tolist())))
    print()
    print(format_metrics("Label scoring (calibrated)", compute_metrics(y_true, test["pred_calibrated"].tolist())))
    print(f"\nmean seconds/pair: {test['seconds'].mean():.2f}")

    # 4. Save test predictions (with probabilities) for error analysis.
    out_dir = DATA_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_tag = args.model.split("/")[-1]
    out_path = out_dir / f"label_scoring_{model_tag}_2022_n{args.n_per_label}_s{args.seed}.csv"
    test.to_csv(out_path, index=False)
    print(f"Saved predictions to {out_path.relative_to(DATA_DIR.parent)}")


if __name__ == "__main__":
    main()
