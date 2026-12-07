"""Error analysis for the eligibility classifier (no model needed).

AI attribution: this file was generated with Claude Code (Claude Opus 5.5)
and then reviewed and tested by the eligibility owner. See ATTRIBUTION.md.

Reads the saved predictions of the main methods on the same 150 TREC 2022
test pairs and produces:
    docs/figures/confusion_matrices.png   - zero-shot vs few-shot vs LoRA, side by side
    data/results/lora_errors_for_review.csv - every LoRA mistake with the patient note,
                                              trial and criteria, for manual grouping
Run:
    python -m src.eligibility.error_analysis
"""

from __future__ import annotations

import pandas as pd

from .data import DATA_DIR, PROJECT_ROOT, load_topics, load_trials
from .evaluate import LABEL_ORDER, compute_metrics

RESULTS = DATA_DIR / "results"
FIGURES = PROJECT_ROOT / "docs" / "figures"

# (title, results file, prediction column) for the methods we compare.
METHODS = [
    ("Zero-shot + calibration", "label_scoring_zero_shot_Qwen2.5-1.5B-Instruct_2022_n50_s0.csv", "pred_calibrated"),
    ("Few-shot + calibration", "label_scoring_few_shot_Qwen2.5-1.5B-Instruct_2022_n50_s0.csv", "pred_calibrated"),
    ("LoRA fine-tuned", "label_scoring_lora_lora_Qwen2.5-1.5B-Instruct_r16_lr0.0002_2022_n50_s0.csv", "pred_raw"),
]
SHORT = {"not_relevant": "not rel.", "excluded": "excluded", "eligible": "eligible"}


def plot_confusion_matrices(path) -> pd.DataFrame:
    """One confusion matrix per method (rows = true label, columns = predicted)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(METHODS), figsize=(4.2 * len(METHODS), 4))
    summary = []
    for ax, (title, file, col) in zip(axes, METHODS):
        df = pd.read_csv(RESULTS / file)
        m = compute_metrics(df["label_name"].tolist(), df[col].tolist())
        cm = m["confusion_matrix"].values
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=50)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12,
                        color="white" if cm[i, j] > 30 else "black")
        ax.set_xticks(range(3), [SHORT[l] for l in LABEL_ORDER])
        ax.set_yticks(range(3), [SHORT[l] for l in LABEL_ORDER])
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{title}\nacc {m['accuracy']:.2f} | macro-F1 {m['macro_f1']:.2f}", fontsize=10)
        summary.append({"method": title, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                        **{f"f1_{k}": v for k, v in m["f1_per_class"].items()}})
    fig.suptitle("TREC CT 2022, 150 balanced test pairs (50 per true label)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return pd.DataFrame(summary)


def lora_errors() -> pd.DataFrame:
    """Every pair the LoRA model got wrong, with the text needed to judge why."""
    _, file, col = METHODS[-1]
    df = pd.read_csv(RESULTS / file, dtype={"topic_id": str})
    wrong = df[df[col] != df["label_name"]].copy()
    topics = load_topics(2022)
    trials = load_trials(wrong["nct_id"])   # from the local cache
    wrong["confusion"] = wrong["label_name"] + " -> " + wrong[col]
    wrong["confidence"] = wrong.apply(lambda r: r[f"p_{r[col]}"], axis=1)
    wrong["patient"] = wrong["topic_id"].map(topics)
    wrong["trial_title"] = wrong["nct_id"].map(lambda n: trials[n]["title"])
    wrong["trial_conditions"] = wrong["nct_id"].map(lambda n: trials[n]["conditions"])
    wrong["criteria"] = wrong["nct_id"].map(lambda n: trials[n]["eligibility"])
    keep = ["confusion", "confidence", "topic_id", "nct_id", "trial_title", "trial_conditions", "patient", "criteria"]
    return wrong[keep].sort_values(["confusion", "confidence"], ascending=[True, False])


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    summary = plot_confusion_matrices(FIGURES / "confusion_matrices.png")
    print(summary.round(3).to_string(index=False))
    print(f"\nSaved {FIGURES.relative_to(PROJECT_ROOT)}/confusion_matrices.png")

    errors = lora_errors()
    out = RESULTS / "lora_errors_for_review.csv"
    errors.to_csv(out, index=False)
    print(f"\nLoRA errors by type ({len(errors)} of 150):")
    print(errors["confusion"].value_counts().to_string())
    print(f"Saved {out.relative_to(PROJECT_ROOT)} for manual review")


if __name__ == "__main__":
    main()
