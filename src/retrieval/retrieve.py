"""Retrieval half of TrialMatch: patient description in, ranked trials out.

This is the final pipeline from notebooks 01-04, packaged so the demo and the
eligibility half can call it:

    1. TF-IDF (stopwords + sublinear TF) and MiniLM each score every trial.
    2. Each model's top 1000 scores are min-max normalized and combined as
       0.5 * TF-IDF + 0.5 * MiniLM (the weight picked on 2021 in notebook 03).
    3. The fine-tuned cross-encoder from notebook 04 reorders the top 100.

Usage:
    from src.retrieval import TrialRetriever, load_trial_pool
    retriever = TrialRetriever(load_trial_pool())
    results = retriever.search("A 45-year-old man with ...", k=10)
    # each result is a trial dict (same keys as src.eligibility.data.load_trials)
    # plus rank, retrieval_score and rerank_score

compute_embeddings is adapted from hwk6. The reranker must first be trained
with notebooks/04_rerank.ipynb, which saves it to models/cross_encoder_trialmatch.
Without it, search() falls back to the hybrid ranking and prints a warning.

Written with AI assistance; see ATTRIBUTION.md.
"""

import os

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from src.eligibility.data import DATA_DIR, PROJECT_ROOT, load_qrels, load_trials

DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_DIR = PROJECT_ROOT / "models" / "cross_encoder_trialmatch"
EMBEDDING_CACHE = DATA_DIR / "raw" / "embeddings" / "minilm_pool.npz"
TFIDF_PARAMS = dict(stop_words="english", sublinear_tf=True)
HYBRID_WEIGHT = 0.5      # weight on TF-IDF, chosen on 2021 (notebook 03)
CANDIDATES = 1000        # how many trials each first-stage model keeps
RERANK_TOP = 100         # how many hybrid results the cross-encoder reorders


def trial_to_text(trial):
    """Join the useful fields of a trial into one string to index."""
    parts = [trial["title"], trial["conditions"], trial["summary"], trial["eligibility"]]
    return " ".join([p for p in parts if p])


def load_trial_pool(years=(2021, 2022)):
    """All trials judged in the given TREC years (the pool we evaluated on)."""
    nct_ids = pd.concat([load_qrels(year)["nct_id"] for year in years]).unique()
    return load_trials(nct_ids, source="ir_datasets")


def compute_embeddings(texts, model, tokenizer, device, pooling="mean", batch_size=32, max_length=512):
    """Embed a list of texts in batches. Mean pooling ignores padding tokens."""
    embeddings = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True,
                           truncation=True, max_length=max_length).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        if pooling == "cls":
            emb = outputs.last_hidden_state[:, 0, :]
        else:
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            emb = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1)
        embeddings.append(emb.float().cpu().numpy())
    return np.vstack(embeddings)


def top_k_normalized(scores, k):
    """Indices of the k highest scores and those scores min-max scaled to 0-1."""
    top = np.argsort(-scores)[:k]
    low, high = scores[top].min(), scores[top].max()
    if high == low:
        return top, np.ones(len(top))
    return top, (scores[top] - low) / (high - low)


def combine_scores(tfidf_scores, dense_scores, weight=HYBRID_WEIGHT, k=CANDIDATES):
    """weight * TF-IDF + (1 - weight) * dense, as in notebook 03.

    Each model keeps its own top k, scaled to 0-1. A trial missing from one
    model's top k gets 0 from that model. Returns (index, score) pairs, best first.
    """
    combined = {}
    for scores, w in [(tfidf_scores, weight), (dense_scores, 1 - weight)]:
        top, norm = top_k_normalized(scores, k)
        for j, s in zip(top, norm):
            combined[j] = combined.get(j, 0) + w * s
    return sorted(combined.items(), key=lambda item: -item[1])


class TrialRetriever:
    """Holds the TF-IDF index, trial embeddings and reranker for one trial pool."""

    def __init__(self, trials, dense_model=DENSE_MODEL, reranker_dir=RERANKER_DIR,
                 embedding_cache=EMBEDDING_CACHE, weight=HYBRID_WEIGHT, device=None):
        self.trials = trials
        self.trial_ids = list(trials.keys())
        self.weight = weight
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        trial_texts = [trial_to_text(trials[t]) for t in self.trial_ids]

        print(f"Building TF-IDF index over {len(trial_texts)} trials...")
        self.vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
        self.tfidf_matrix = self.vectorizer.fit_transform(trial_texts)

        self.dense_tokenizer = AutoTokenizer.from_pretrained(dense_model)
        self.dense_model = AutoModel.from_pretrained(dense_model).to(self.device).eval()
        if self.device == "cuda":
            self.dense_model = self.dense_model.half()
        self.trial_emb = self._trial_embeddings(trial_texts, embedding_cache)

        self.reranker = None
        if os.path.isdir(reranker_dir):
            self.rerank_tokenizer = AutoTokenizer.from_pretrained(reranker_dir)
            self.reranker = AutoModelForSequenceClassification.from_pretrained(reranker_dir)
            self.reranker = self.reranker.to(self.device).eval()
        else:
            print(f"Warning: no reranker at {reranker_dir}. Run notebooks/04_rerank.ipynb "
                  "to train it. Using the hybrid ranking only.")

    def _trial_embeddings(self, trial_texts, cache_path):
        """Load cached trial embeddings if they match this pool, otherwise compute them."""
        if cache_path is not None and os.path.exists(cache_path):
            cache = np.load(cache_path)
            if list(cache["ids"]) == self.trial_ids:
                return cache["emb"]
        print(f"Embedding {len(trial_texts)} trials (cached after the first run)...")
        emb = compute_embeddings(trial_texts, self.dense_model, self.dense_tokenizer, self.device)
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        if cache_path is not None:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            np.savez(cache_path, ids=np.array(self.trial_ids), emb=emb)
        return emb

    def hybrid_ranking(self, patient_text):
        """First stage: TF-IDF + MiniLM. Returns (nct_id, score) pairs, best first."""
        tfidf_scores = (self.vectorizer.transform([patient_text]) @ self.tfidf_matrix.T).toarray()[0]
        query = compute_embeddings([patient_text], self.dense_model, self.dense_tokenizer, self.device)[0]
        dense_scores = self.trial_emb @ (query / np.linalg.norm(query))
        combined = combine_scores(tfidf_scores, dense_scores, self.weight)
        return [(self.trial_ids[j], score) for j, score in combined]

    def rerank_scores(self, patient_text, nct_ids, batch_size=32):
        """Cross-encoder score for each (patient, trial) pair. Higher = more relevant."""
        texts = [trial_to_text(self.trials[n]) for n in nct_ids]
        scores = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            inputs = self.rerank_tokenizer([patient_text] * len(batch), batch, padding=True,
                                           truncation="longest_first", max_length=512,
                                           return_tensors="pt").to(self.device)
            with torch.no_grad():
                scores.extend(self.reranker(**inputs).logits[:, 0].float().cpu().tolist())
        return scores

    def search(self, patient_text, k=10, rerank_top=RERANK_TOP):
        """Return the top k trials for one patient description, best first."""
        ranking = self.hybrid_ranking(patient_text)
        rerank = {}
        if self.reranker is not None and rerank_top > 0:
            top_ids = [n for n, _ in ranking[:rerank_top]]
            rerank = dict(zip(top_ids, self.rerank_scores(patient_text, top_ids)))
            reordered = sorted(ranking[:rerank_top], key=lambda item: -rerank[item[0]])
            ranking = reordered + ranking[rerank_top:]

        results = []
        for rank, (nct_id, score) in enumerate(ranking[:k]):
            results.append({**self.trials[nct_id], "rank": rank + 1,
                            "retrieval_score": float(score), "rerank_score": rerank.get(nct_id)})
        return results

    def run_topics(self, topics, k=1000, rerank_top=RERANK_TOP):
        """Rank trials for many patients at once, in the run format used by the notebooks.

        To reproduce the notebook numbers, build the retriever on a single year's
        pool, e.g. TrialRetriever(load_trial_pool(years=(2022,))), because TF-IDF
        weights depend on which trials are in the index.
        """
        rows = []
        for topic_id, text in topics.items():
            for r in self.search(text, k=k, rerank_top=rerank_top):
                rows.append((topic_id, r["nct_id"], k - r["rank"] + 1, r["rank"]))
        return pd.DataFrame(rows, columns=["topic_id", "nct_id", "score", "rank"])


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print('Usage: python -m src.retrieval.retrieve "Insert patient description here"')
        sys.exit(1)
    patient = " ".join(sys.argv[1:])
    retriever = TrialRetriever(load_trial_pool())
    for r in retriever.search(patient, k=10):
        print(f"{r['rank']:>2}. {r['nct_id']}  {r['title'][:90]}")