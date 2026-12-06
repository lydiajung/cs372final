"""Run the zero-shot eligibility classifier on a balanced sample and score it.

AI attribution: this file was generated with Claude Code (Claude Opus 5.5)
and then reviewed and tested by the eligibility owner. See ATTRIBUTION.md.

Example (laptop, quick check):
    python -m src.eligibility.run_zero_shot --year 2022 --n-per-label 10

Example (GPU, final numbers on the 2021 trial snapshot):
    python -m src.eligibility.run_zero_shot --year 2022 --n-per-label 150 \
        --model Qwen/Qwen2.5-1.5B-Instruct --source ir_datasets
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from .data import DATA_DIR, load_qrels, load_topics, load_trials, sample_pairs
from .evaluate import compute_metrics, format_metrics, majority_baseline
from .llm import DEFAULT_MODEL, LocalLLM
from .zero_shot import ZeroShotClassifier


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--year", type=int, default=2022, choices=[2021, 2022])
    parser.add_argument("--n-per-label", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--source", default="api", choices=["api", "ir_datasets"])
    args = parser.parse_args()

    # 1. Data: patients, labels, a fixed balanced sample, and the trials it needs.
    topics = load_topics(args.year)
    pairs = sample_pairs(load_qrels(args.year), args.n_per_label, seed=args.seed)
    trials = load_trials(pairs["nct_id"], source=args.source)
    pairs = pairs[pairs["nct_id"].isin(trials)].reset_index(drop=True)
    print(f"Evaluating {len(pairs)} pairs from TREC CT {args.year}")

    # 2. Model + classifier.
    classifier = ZeroShotClassifier(LocalLLM(args.model))

    # 3. Predict every pair, timing each call.
    rows = []
    for i, pair in pairs.iterrows():
        start = time.time()
        result = classifier.predict(topics[pair.topic_id], trials[pair.nct_id])
        rows.append({**pair.to_dict(), "pred": result["label"], "parsed": result["parsed"],
                     "raw": result["raw"], "seconds": time.time() - start})
        print(f"  [{i + 1}/{len(pairs)}] true={pair.label_name:<12} pred={result['label']:<12} raw={result['raw']!r}")
    results = pd.DataFrame(rows)

    # 4. Score against the majority-class baseline (fit on 2021 labels).
    train_labels = load_qrels(2021)["label_name"].tolist()
    print()
    print(format_metrics("Majority baseline", compute_metrics(
        results["label_name"].tolist(), majority_baseline(results["label_name"].tolist(), train_labels))))
    print()
    print(format_metrics("Zero-shot LLM", compute_metrics(results["label_name"].tolist(), results["pred"].tolist())))
    print(f"\nUnparsed replies: {(~results['parsed']).sum()}/{len(results)}   "
          f"mean seconds/pair: {results['seconds'].mean():.2f}")

    # 5. Save predictions for error analysis later.
    out_dir = DATA_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_tag = args.model.split("/")[-1]
    out_path = out_dir / f"zero_shot_{model_tag}_{args.year}_n{args.n_per_label}_s{args.seed}.csv"
    results.to_csv(out_path, index=False)
    print(f"Saved predictions to {out_path.relative_to(DATA_DIR.parent)}")


if __name__ == "__main__":
    main()
