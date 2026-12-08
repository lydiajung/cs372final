"""Compare three extraction prompt designs against hand-labeled patient notes.

Written with AI assistance; see ATTRIBUTION.md.

Step A (once, laptop is fine, no model needed): create the labeling sheet
    python -m src.eligibility.run_extraction --make-template --n 15
  then fill in age / sex / conditions for each row of data/extraction_gold.csv.

Step B (GPU): run all three prompt designs and compare
    python -m src.eligibility.run_extraction --model Qwen/Qwen2.5-1.5B-Instruct

Step C (laptop is fine, no model needed): after correcting labels or the
scoring code, re-score the replies saved by step B
    python -m src.eligibility.run_extraction --rescore --model Qwen/Qwen2.5-1.5B-Instruct
"""

from __future__ import annotations

import argparse
import random
import time

import pandas as pd

from .data import DATA_DIR, load_topics
from .extraction import PROMPT_DESIGNS, build_messages, normalize, normalize_conditions, parse_json, score_extractions

GOLD_PATH = DATA_DIR / "extraction_gold.csv"


def make_template(n: int, seed: int) -> None:
    """Write a CSV of n random 2021 patient notes with empty label columns."""
    if GOLD_PATH.exists():
        raise SystemExit(f"{GOLD_PATH} already exists; delete it first if you really want a new one.")
    topics = load_topics(2021)   # 2021 = development data; 2022 stays untouched for testing
    ids = sorted(random.Random(seed).sample(sorted(topics, key=int), n), key=int)
    sheet = pd.DataFrame({"topic_id": ids, "age": "", "sex": "", "conditions": "",
                          "patient_text": [topics[i] for i in ids]})
    sheet.to_csv(GOLD_PATH, index=False)
    print(f"Wrote {n} notes to {GOLD_PATH.relative_to(DATA_DIR.parent)}. Fill in age, sex, conditions.")


def load_gold() -> pd.DataFrame:
    """Read the labeled sheet; rows without a sex label count as not yet labeled and are skipped."""
    sheet = pd.read_csv(GOLD_PATH, dtype=str).fillna("")
    sheet = sheet[sheet["sex"].str.strip() != ""].reset_index(drop=True)
    if sheet.empty:
        raise SystemExit(f"No labeled rows in {GOLD_PATH} yet. Fill in age, sex, conditions first.")
    return sheet


def gold_record(row: pd.Series) -> dict:
    """Convert one row of the hand-labelled sheet into the extraction format."""
    age = row["age"].strip().lower()
    return {"age": None if age in {"", "unknown", "none", "null"} else int(float(age)),
            "sex": row["sex"].strip().lower(),
            "conditions": normalize_conditions(row["conditions"])}


def main():
    """Make the labelling sheet, or run the extraction prompts and score
    them against the hand labels."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--make-template", action="store_true", help="create the labeling sheet and exit")
    parser.add_argument("--n", type=int, default=15, help="number of notes in the labeling sheet")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--rescore", action="store_true",
                        help="re-score saved replies against the current labels (no model needed)")
    args = parser.parse_args()

    if args.make_template:
        make_template(args.n, args.seed)
        return

    sheet = load_gold()
    tag = args.model.split("/")[-1]
    out_dir = DATA_DIR / "results"
    predictions_path = out_dir / f"extraction_predictions_{tag}.csv"

    if args.rescore:
        # Reuse the model replies saved by an earlier run; no model is loaded.
        saved = pd.read_csv(predictions_path, dtype=str).fillna("")
        replies = {d: dict(zip(saved.loc[saved["design"] == d, "topic_id"], saved.loc[saved["design"] == d, "reply"]))
                   for d in PROMPT_DESIGNS if d in set(saved["design"])}
        # Keep the timings measured during the original model run.
        old_summary = pd.read_csv(out_dir / f"extraction_summary_{tag}.csv", index_col="design")
        seconds = old_summary["seconds_per_note"].to_dict()
        print(f"Re-scoring saved replies from {predictions_path.relative_to(DATA_DIR.parent)}")
    else:
        from .llm import LocalLLM   # imported here so --make-template / --rescore never load torch
        llm = LocalLLM(args.model)
        replies, seconds = {}, {}
        for design in PROMPT_DESIGNS:
            replies[design], times = {}, []
            for _, row in sheet.iterrows():
                start = time.time()
                replies[design][row["topic_id"]] = llm.chat(build_messages(row["patient_text"], design),
                                                            max_new_tokens=150)
                times.append(time.time() - start)
            seconds[design] = sum(times) / len(times)
            print(f"  finished design '{design}'")

    table, rows = score_replies(sheet, replies, seconds)
    print(f"\nPrompt design comparison ({len(sheet)} hand-labeled notes):")
    print(table.round(3).to_string())

    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / f"extraction_summary_{tag}.csv")
    pd.DataFrame(rows).to_csv(predictions_path, index=False)   # replies unchanged; parsed fields refreshed
    print(f"\nSaved results to data/results/extraction_*_{tag}.csv")


def score_replies(sheet: pd.DataFrame, replies: dict, seconds: dict):
    """Parse every saved reply and score each design against the hand labels.

    replies: {design: {topic_id: model reply text}}
    Returns (summary table, per-note rows).
    """
    gold = [gold_record(row) for _, row in sheet.iterrows()]
    summary, rows = [], []
    for design, by_topic in replies.items():
        predictions, n_valid = [], 0
        for (_, row), g in zip(sheet.iterrows(), gold):
            reply = by_topic[row["topic_id"]]
            raw = parse_json(reply)
            n_valid += raw is not None
            pred = normalize(raw)
            predictions.append(pred)
            rows.append({"design": design, "topic_id": row["topic_id"], "reply": reply,
                         "pred_age": pred["age"], "gold_age": g["age"],
                         "pred_sex": pred["sex"], "gold_sex": g["sex"],
                         "pred_conditions": "; ".join(pred["conditions"]),
                         "gold_conditions": "; ".join(g["conditions"])})
        summary.append({"design": design, "valid_json": n_valid / len(gold),
                        **score_extractions(predictions, gold), "seconds_per_note": seconds[design]})
    return pd.DataFrame(summary).set_index("design"), rows


if __name__ == "__main__":
    main()
