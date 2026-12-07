"""Compare three extraction prompt designs against hand-labeled patient notes.

AI attribution: this file was generated with Claude Code (Claude Opus 5.5)
and then reviewed and tested by the eligibility owner. See ATTRIBUTION.md.

Step A (once, laptop is fine, no model needed): create the labeling sheet
    python -m src.eligibility.run_extraction --make-template --n 15
  then fill in age / sex / conditions for each row of data/extraction_gold.csv.

Step B (GPU): run all three prompt designs and compare
    python -m src.eligibility.run_extraction --model Qwen/Qwen2.5-1.5B-Instruct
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
    age = row["age"].strip().lower()
    return {"age": None if age in {"", "unknown", "none", "null"} else int(float(age)),
            "sex": row["sex"].strip().lower(),
            "conditions": normalize_conditions(row["conditions"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--make-template", action="store_true", help="create the labeling sheet and exit")
    parser.add_argument("--n", type=int, default=15, help="number of notes in the labeling sheet")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    args = parser.parse_args()

    if args.make_template:
        make_template(args.n, args.seed)
        return

    from .llm import LocalLLM   # imported here so --make-template never loads torch

    sheet = load_gold()
    gold = [gold_record(row) for _, row in sheet.iterrows()]
    print(f"Evaluating {len(gold)} hand-labeled notes")
    llm = LocalLLM(args.model)

    summary, rows = [], []
    for design in PROMPT_DESIGNS:
        predictions, n_valid, seconds = [], 0, []
        for (_, row), g in zip(sheet.iterrows(), gold):
            start = time.time()
            reply = llm.chat(build_messages(row["patient_text"], design), max_new_tokens=150)
            seconds.append(time.time() - start)
            raw = parse_json(reply)
            n_valid += raw is not None
            pred = normalize(raw)
            predictions.append(pred)
            rows.append({"design": design, "topic_id": row["topic_id"], "reply": reply,
                         "pred_age": pred["age"], "gold_age": g["age"],
                         "pred_sex": pred["sex"], "gold_sex": g["sex"],
                         "pred_conditions": "; ".join(pred["conditions"]),
                         "gold_conditions": "; ".join(g["conditions"])})
        metrics = score_extractions(predictions, gold)
        summary.append({"design": design, "valid_json": n_valid / len(gold), **metrics,
                        "seconds_per_note": sum(seconds) / len(seconds)})
        print(f"  finished design '{design}'")

    table = pd.DataFrame(summary).set_index("design")
    print("\nPrompt design comparison:")
    print(table.round(3).to_string())

    out_dir = DATA_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.model.split("/")[-1]
    table.to_csv(out_dir / f"extraction_summary_{tag}.csv")
    pd.DataFrame(rows).to_csv(out_dir / f"extraction_predictions_{tag}.csv", index=False)
    print(f"\nSaved summary and per-note predictions to data/results/extraction_*_{tag}.csv")


if __name__ == "__main__":
    main()
