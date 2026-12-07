"""Fast unit tests for the retrieval package (no model download needed).

The end-to-end test builds a tiny, randomly initialized BERT so it runs offline
in a few seconds. Its rankings are meaningless; it only checks that the pieces fit.

Written with AI assistance; see ATTRIBUTION.md.

Run with:  python -m pytest tests/ -q
"""

import numpy as np
import pandas as pd
import pytest
from transformers import BertConfig, BertForSequenceClassification, BertModel, BertTokenizer

from src.retrieval import TrialRetriever, evaluate_run, trial_to_text
from src.retrieval.retrieve import combine_scores

TRIALS = {
    "NCT1": {"nct_id": "NCT1", "title": "Metformin in type 2 diabetes", "conditions": "diabetes",
             "summary": "blood sugar control", "eligibility": "adults with diabetes"},
    "NCT2": {"nct_id": "NCT2", "title": "Asthma inhaler study", "conditions": "asthma",
             "summary": None, "eligibility": "children with asthma"},
    "NCT3": {"nct_id": "NCT3", "title": "Knee pain after surgery", "conditions": "knee pain",
             "summary": "pain control", "eligibility": "adults after knee surgery"},
}


def test_trial_to_text_skips_missing_fields():
    assert trial_to_text(TRIALS["NCT2"]) == "Asthma inhaler study asthma children with asthma"


def test_evaluate_run_perfect_and_reversed():
    qrels = pd.DataFrame({"topic_id": ["1", "1", "1"], "nct_id": ["A", "B", "C"], "label": [2, 1, 0]})
    perfect = pd.DataFrame({"topic_id": "1", "nct_id": ["A", "B", "C"], "score": [3, 2, 1], "rank": [1, 2, 3]})
    reversed_run = perfect.assign(nct_id=["C", "B", "A"])
    best = evaluate_run(perfect, qrels, k=2, recall_k=2).iloc[0]
    worst = evaluate_run(reversed_run, qrels, k=2, recall_k=2).iloc[0]
    assert best["ndcg@2"] == pytest.approx(1.0)
    assert best["p@2"] == 1.0 and best["recall@2"] == 1.0
    assert worst["ndcg@2"] < best["ndcg@2"]
    assert worst["p@2"] == 0.5


def test_evaluate_run_skips_topics_without_relevant_trials():
    qrels = pd.DataFrame({"topic_id": ["1"], "nct_id": ["A"], "label": [0]})
    run = pd.DataFrame({"topic_id": ["1"], "nct_id": ["A"], "score": [1.0], "rank": [1]})
    assert len(evaluate_run(run, qrels)) == 0


def test_combine_scores_weights_and_missing_trials():
    tfidf = np.array([1.0, 0.0, 0.5])
    dense = np.array([0.0, 1.0, 0.5])
    # Each model keeps only its top 2, so trial 1 is missing from TF-IDF and trial 0 from dense.
    combined = dict(combine_scores(tfidf, dense, weight=0.5, k=2))
    assert combined[0] == pytest.approx(0.5)
    assert combined[1] == pytest.approx(0.5)
    assert combined[2] == pytest.approx(0.0)
    assert dict(combine_scores(tfidf, dense, weight=1.0, k=3))[0] == pytest.approx(1.0)


@pytest.fixture
def tiny_models(tmp_path):
    words = " ".join(trial_to_text(t) for t in TRIALS.values()).lower().split()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(set(words) | {"patient"})
    (tmp_path / "vocab.txt").write_text("\n".join(vocab))
    tokenizer = BertTokenizer(str(tmp_path / "vocab.txt"))
    config = BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=32, num_labels=1)
    dense_dir, rerank_dir = tmp_path / "dense", tmp_path / "rerank"
    BertModel(config).save_pretrained(dense_dir)
    BertForSequenceClassification(config).save_pretrained(rerank_dir)
    tokenizer.save_pretrained(dense_dir)
    tokenizer.save_pretrained(rerank_dir)
    return dense_dir, rerank_dir, tmp_path


def test_retriever_end_to_end(tiny_models):
    dense_dir, rerank_dir, tmp_path = tiny_models
    cache = tmp_path / "emb.npz"
    retriever = TrialRetriever(TRIALS, dense_model=str(dense_dir), reranker_dir=str(rerank_dir),
                               embedding_cache=cache, device="cpu")
    results = retriever.search("patient with diabetes and high blood sugar", k=3)
    assert [r["rank"] for r in results] == [1, 2, 3]
    assert sorted(r["nct_id"] for r in results) == ["NCT1", "NCT2", "NCT3"]
    assert all(r["rerank_score"] is not None for r in results)
    scores = [r["rerank_score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert cache.exists()

    run = retriever.run_topics({"1": "asthma inhaler", "2": "knee surgery pain"}, k=2)
    assert list(run.columns) == ["topic_id", "nct_id", "score", "rank"]
    assert len(run) == 4


def test_retriever_without_reranker_uses_hybrid(tiny_models, tmp_path):
    dense_dir, _, _ = tiny_models
    retriever = TrialRetriever(TRIALS, dense_model=str(dense_dir),
                               reranker_dir=str(tmp_path / "missing"), embedding_cache=None,
                               weight=1.0, device="cpu")
    results = retriever.search("asthma inhaler", k=2, rerank_top=100)
    assert results[0]["nct_id"] == "NCT2"   # weight=1.0 means TF-IDF only, so this is an easy match
    assert results[0]["rerank_score"] is None