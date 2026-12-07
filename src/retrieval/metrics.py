"""Ranking metrics for the retrieval half of TrialMatch.

A "run" is a DataFrame with columns topic_id, nct_id, score, rank (rank 1 = best).
Labels follow TREC Clinical Trials: 0 = not relevant, 1 = excluded, 2 = eligible.
For P@k and Recall@k, labels 1 and 2 both count as relevant. For nDCG@k the
label itself is the gain, so an eligible trial is worth twice an excluded one.

Written with AI assistance; see ATTRIBUTION.md.
"""

import numpy as np
import pandas as pd


def evaluate_run(run, qrels, k=10, recall_k=100):
    """Return one row per topic with ndcg@k, p@k and recall@recall_k.

    Trials that were never judged count as not relevant (label 0).
    Topics with no relevant trials in the qrels are skipped.
    """
    label_lookup = {(r.topic_id, r.nct_id): r.label for r in qrels.itertuples()}
    discounts = 1 / np.log2(np.arange(2, k + 2))
    results = []
    for topic_id, group in run.groupby("topic_id"):
        ranked = group.sort_values("rank")["nct_id"].tolist()
        labels = np.array([label_lookup.get((topic_id, n), 0) for n in ranked])
        topic_labels = qrels[qrels["topic_id"] == topic_id]["label"].values
        n_relevant = (topic_labels >= 1).sum()
        if n_relevant == 0:
            continue

        p_at_k = np.mean(labels[:k] >= 1)
        r_at_k = (labels[:recall_k] >= 1).sum() / n_relevant
        dcg = np.sum(labels[:k] * discounts[:len(labels[:k])])
        ideal = np.sort(topic_labels)[::-1][:k]
        idcg = np.sum(ideal * discounts[:len(ideal)])
        results.append((topic_id, dcg / idcg, p_at_k, r_at_k))
    return pd.DataFrame(results, columns=["topic_id", f"ndcg@{k}", f"p@{k}", f"recall@{recall_k}"])