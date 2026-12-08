"""Fine-tune the eligibility model with LoRA on TREC 2021, then test on TREC 2022.

Written with AI assistance; see ATTRIBUTION.md.

Data split (all by patient, so no patient appears in two splits):
    train      : 2021 pairs from 60 patients, balanced per label (400 each by default)
    validation : 2021 pairs from 15 held-out patients (early stopping, curves,
                 and the calibration prior)
    test       : the same 150 balanced 2022 pairs used by every earlier iteration

Example (GPU; -u prints progress immediately when piping to tee):
    python -u -m src.eligibility.run_lora --model Qwen/Qwen2.5-1.5B-Instruct
"""

from __future__ import annotations

import argparse
import gc
import json
import random
from pathlib import Path

import pandas as pd
import torch

from .calibration import argmax_label, calibrate, fit_prior
from .data import PROJECT_ROOT, DATA_DIR, load_eval_set, load_qrels, load_topics, load_trials, sample_pairs
from .evaluate import compute_metrics, format_metrics, majority_baseline
from .llm import LocalLLM, pick_device
from .lora import encode_example, history_from_log, load_lora_model, plot_history, train
from .run_label_scoring import probs_of, score_pairs
from .zero_shot import LabelScorer


def split_topics(topic_ids: list[str], n_val: int, seed: int) -> tuple[set[str], set[str]]:
    """Hold out n_val patients for validation; the rest are for training."""
    shuffled = sorted(topic_ids, key=int)
    random.Random(seed).shuffle(shuffled)
    return set(shuffled[n_val:]), set(shuffled[:n_val])


def encode_pairs(tokenizer, pairs: pd.DataFrame, topics: dict, trials: dict, max_length: int) -> list[dict]:
    """Turn labelled (patient, trial) pairs into training examples, skipping
    pairs whose trial is missing or whose prompt is too long."""
    examples = []
    for _, p in pairs.iterrows():
        if p.nct_id in trials:
            ex = encode_example(tokenizer, topics[p.topic_id], trials[p.nct_id], p.label_name, max_length)
            if ex is not None:
                examples.append(ex)
    return examples


def main():
    """Train the LoRA adapter, keep the best checkpoint by validation loss,
    and evaluate it on the 2022 test pairs."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--train-per-label", type=int, default=400)
    parser.add_argument("--val-per-label", type=int, default=30)
    parser.add_argument("--val-topics", type=int, default=15)
    parser.add_argument("--test-per-label", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--r", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--eval-every", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--source", default="api", choices=["api", "ir_datasets"])
    parser.add_argument("--run-name", default=None, help="folder name under models/ (default: lora_<model>_r<r>_lr<lr>)")
    parser.add_argument("--eval-only", action="store_true",
                        help="skip training; evaluate the adapter already saved in models/<run-name> "
                             "(e.g. after the session ran out of time mid-training)")
    parser.add_argument("--from-log", default=None,
                        help="with --eval-only: rebuild training_history.csv and the curves from this log file")
    args = parser.parse_args()

    device = pick_device()
    tag = args.model.split("/")[-1]
    run_name = args.run_name or f"lora_{tag}_r{args.r}_lr{args.lr:g}"
    out_dir = PROJECT_ROOT / "models" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Data: split 2021 patients into train / validation, sample balanced pairs.
    topics = load_topics(2021)
    train_topics, val_topics = split_topics(list(topics), args.val_topics, args.seed)
    qrels = load_qrels(2021)
    train_pairs = sample_pairs(qrels[qrels["topic_id"].isin(train_topics)], args.train_per_label, args.seed)
    val_pairs = sample_pairs(qrels[qrels["topic_id"].isin(val_topics)], args.val_per_label, args.seed)
    print(f"2021 split: {len(train_topics)} train patients, {len(val_topics)} validation patients")
    print("Loading trials (the first run fetches ~1500 trials from the API; this takes a while)...")
    trials = load_trials(pd.concat([train_pairs, val_pairs])["nct_id"], source=args.source)

    if args.eval_only:
        if not (out_dir / "adapter_config.json").exists():
            raise SystemExit(f"No saved adapter in {out_dir}; train first.")
        print(f"Evaluation only: using the adapter saved in {out_dir}")
        if args.from_log:
            history = history_from_log(Path(args.from_log).read_text())
            print(f"Rebuilt {len(history)} evaluation points from {args.from_log}")
            pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)
            plot_history(history, out_dir / "training_curves.png")
    else:
        train_and_save(args, out_dir, device, topics, trials, train_pairs, val_pairs)

    evaluate(args, out_dir, run_name, topics, trials, val_pairs, qrels)


def train_and_save(args, out_dir, device, topics, trials, train_pairs, val_pairs):
    """Steps 2-3: build the LoRA model, encode the data, train, save curves."""
    # 2. Model and encoded examples.
    model = load_lora_model(args.model, args.r, args.alpha, args.lora_dropout, device)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train_examples = encode_pairs(tokenizer, train_pairs, topics, trials, args.max_length)
    val_examples = encode_pairs(tokenizer, val_pairs, topics, trials, args.max_length)
    print(f"Encoded {len(train_examples)} training and {len(val_examples)} validation examples")

    # 3. Train (the best adapter by validation loss is saved to out_dir).
    history = train(model, tokenizer, train_examples, val_examples, out_dir, device,
                    epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, grad_accum=args.grad_accum,
                    eval_every=args.eval_every, seed=args.seed)
    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)
    plot_history(history, out_dir / "training_curves.png")
    (out_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2))

    # Free the training model before loading the merged one for evaluation.
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def evaluate(args, out_dir, run_name, topics, trials, val_pairs, qrels):
    """Step 4: score the 2022 test pairs with the fine-tuned model, like every earlier iteration."""
    scorer = LabelScorer(LocalLLM(args.model, adapter_path=str(out_dir)))
    val = score_pairs(scorer, topics, val_pairs[val_pairs["nct_id"].isin(trials)].reset_index(drop=True),
                      trials, name="2021 validation")
    prior = fit_prior([probs_of(row) for _, row in val.iterrows()])
    print("\nLabel prior of the fine-tuned model (2021 validation):", {k: round(v, 3) for k, v in prior.items()})

    test = score_pairs(scorer, *load_eval_set(2022, args.test_per_label, args.seed, args.source), name="2022 test")
    test["pred_raw"] = [argmax_label(probs_of(row)) for _, row in test.iterrows()]
    test["pred_calibrated"] = [argmax_label(calibrate(probs_of(row), prior)) for _, row in test.iterrows()]

    y_true = test["label_name"].tolist()
    print()
    print(format_metrics("Majority baseline", compute_metrics(y_true, majority_baseline(y_true, qrels["label_name"].tolist()))))
    print()
    print(format_metrics("LoRA fine-tuned (raw)", compute_metrics(y_true, test["pred_raw"].tolist())))
    print()
    print(format_metrics("LoRA fine-tuned (calibrated)", compute_metrics(y_true, test["pred_calibrated"].tolist())))
    print(f"\nmean seconds/pair: {test['seconds'].mean():.2f}")

    out_path = DATA_DIR / "results" / f"label_scoring_lora_{run_name}_2022_n{args.test_per_label}_s{args.seed}.csv"
    test.to_csv(out_path, index=False)
    print(f"Saved predictions to {out_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
