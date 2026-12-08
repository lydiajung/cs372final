"""End-to-end evaluation: retrieval (Partner 1) followed by eligibility re-ranking (Partner 2).

Written with AI assistance; see ATTRIBUTION.md.

Question: does scoring eligibility improve the trial ranking a patient sees?

For every TREC 2022 patient we take the top-K trials from a saved retrieval run
(data/results/<run>.csv, produced by src/retrieval), score each (patient, trial)
pair with the eligibility model, and re-rank by the *expected TREC gain*

    expected_gain = 2 * P(eligible) + 1 * P(excluded) + 0 * P(not_relevant)

Sorting by expected gain maximizes the expected nDCG (the TREC gains are 2/1/0),
so it is the natural way to use the eligibility probabilities for ranking.

The "oracle" rows re-rank the same top K with the true labels: the best any
eligibility model could do, so we can say how much of the possible gain we get.

The 2x2 ablation compares {hybrid retrieval, + cross-encoder reranker} x
{without, with eligibility re-ranking}. Metrics come from the retrieval
partner's src/retrieval/metrics.evaluate_run, so numbers match theirs:
    nDCG@10 (graded TREC gains), P@10 (eligible or excluded counts as relevant),
    and the patient-centred versions counting only *eligible* trials.

Usage (GPU):
    python -u -m src.eligibility.end_to_end --adapter models/lora_Qwen2.5-1.5B-Instruct_r16_lr0.0002
Re-compute metrics from saved scores (no model needed):
    python -m src.eligibility.end_to_end --metrics-only
"""

from __future__ import annotations

import argparse

import pandas as pd

from src.retrieval.metrics import evaluate_run

from .data import DATA_DIR, PROJECT_ROOT, load_qrels, load_topics, load_trials

RUNS = {"hybrid": "hybrid_2022", "hybrid + cross-encoder": "rerank_finetuned_2022"}
RESULTS = DATA_DIR / "results"


def top_k(run: pd.DataFrame, k: int) -> pd.DataFrame:
    """Keep the top k trials per patient from a ranked run."""
    return run[run["rank"] <= k].sort_values(["topic_id", "rank"]).reset_index(drop=True)


def score_candidates(scorer, candidates: pd.DataFrame, topics: dict, trials: dict) -> pd.DataFrame:
    """Add p_eligible / p_excluded / p_not_relevant to every (topic, trial) row."""
    rows = []
    for i, row in candidates.iterrows():
        trial = trials.get(row.nct_id)
        if trial is None:   # trial could not be loaded: keep it, but with no eligibility signal
            probs = {"eligible": 1 / 3, "excluded": 1 / 3, "not_relevant": 1 / 3}
        else:
            probs = scorer.predict(topics[row.topic_id], trial)["probs"]
        rows.append({**row.to_dict(), **{f"p_{k}": v for k, v in probs.items()}})
        if (i + 1) % 100 == 0 or i + 1 == len(candidates):
            print(f"  scored {i + 1}/{len(candidates)}")
    return pd.DataFrame(rows)


def rerank_by_eligibility(scored: pd.DataFrame) -> pd.DataFrame:
    """New rank within each topic by expected gain (ties broken by the original rank)."""
    df = scored.copy()
    df["expected_gain"] = 2 * df["p_eligible"] + df["p_excluded"]
    df = df.sort_values(["topic_id", "expected_gain", "rank"], ascending=[True, False, True])
    df["rank"] = df.groupby("topic_id").cumcount() + 1
    return df


def oracle_rerank(candidates: pd.DataFrame, qrels: pd.DataFrame) -> pd.DataFrame:
    """Upper bound: re-rank the same top k with the *true* labels (perfect eligibility model)."""
    gain = qrels.set_index(["topic_id", "nct_id"])["label"]
    df = candidates.copy()
    df["true_gain"] = [gain.get(key, 0) for key in zip(df["topic_id"], df["nct_id"])]
    df = df.sort_values(["topic_id", "true_gain", "rank"], ascending=[True, False, True])
    df["rank"] = df.groupby("topic_id").cumcount() + 1
    return df


def metrics_table(runs: dict[str, pd.DataFrame], qrels: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """Mean over topics of nDCG@k and P@k, with all labels and with eligible-only labels."""
    eligible_only = qrels.assign(label=(qrels["label"] == 2).astype(int))
    rows = []
    for name, run in runs.items():
        cols = ["topic_id", "nct_id", "score", "rank"]
        graded = evaluate_run(run[cols], qrels, k=k)
        elig = evaluate_run(run[cols], eligible_only, k=k)
        rows.append({"system": name,
                     f"nDCG@{k}": graded[f"ndcg@{k}"].mean(), f"P@{k}": graded[f"p@{k}"].mean(),
                     f"eligible nDCG@{k}": elig[f"ndcg@{k}"].mean(), f"eligible P@{k}": elig[f"p@{k}"].mean()})
    return pd.DataFrame(rows).set_index("system")


def main():
    """Re-rank the top retrieved trials with the eligibility model (and the
    oracle), then compare all rankings with the retrieval metrics."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", default="models/lora_Qwen2.5-1.5B-Instruct_r16_lr0.0002")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--k", type=int, default=20, help="re-rank the top k retrieved trials per patient")
    parser.add_argument("--metrics-only", action="store_true", help="reuse saved eligibility scores")
    args = parser.parse_args()

    qrels = load_qrels(2022)
    scores_path = lambda run_file: RESULTS / f"e2e_scores_{run_file}_top{args.k}.csv"

    scored = {}
    if not args.metrics_only:
        from .llm import LocalLLM
        from .zero_shot import LabelScorer
        scorer = LabelScorer(LocalLLM(args.model, adapter_path=str(PROJECT_ROOT / args.adapter)))
        topics = load_topics(2022)
        for name, run_file in RUNS.items():
            candidates = top_k(pd.read_csv(RESULTS / f"{run_file}.csv", dtype={"topic_id": str}), args.k)
            print(f"{name}: {len(candidates)} candidate pairs ({candidates['topic_id'].nunique()} patients)")
            trials = load_trials(candidates["nct_id"])
            scored[name] = score_candidates(scorer, candidates, topics, trials)
            scored[name].to_csv(scores_path(run_file), index=False)
    else:
        for name, run_file in RUNS.items():
            scored[name] = pd.read_csv(scores_path(run_file), dtype={"topic_id": str})

    systems = {}
    for name, df in scored.items():
        systems[name] = df                                       # original retrieval order (top k)
        systems[f"{name} + eligibility"] = rerank_by_eligibility(df)
        systems[f"{name} + oracle (true labels)"] = oracle_rerank(df, qrels)
    table = metrics_table(systems, qrels)
    print(f"\nEnd-to-end results, TREC CT 2022 ({qrels['topic_id'].nunique()} patients; "
          f"eligibility re-ranks each system's top {args.k}):")
    print(table.round(4).to_string())
    out = RESULTS / f"e2e_metrics_top{args.k}.csv"
    table.to_csv(out)
    print(f"Saved {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
