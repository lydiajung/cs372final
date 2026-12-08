# TrialMatch
TrialMatch takes a free-text description of a patient and returns a ranked list of clinical trials they might join, each labeled as likely eligible, likely excluded or probably not relevant. It combines a retrieval system (TF-IDF, dense embeddings and a fine-tuned cross-encoder) with a LoRA fine-tuned language model that reads each trial's eligibility criteria.

## What it Does
Finding a clinical trial is hard: ClinicalTrials.gov lists hundreds of thousands of studies, and each one has long inclusion and exclusion criteria. TrialMatch automates the first pass. You paste a short patient description (age, sex, symptoms, diagnoses, treatments) and it:

1. Searches about 26,000 trials and finds the 100 that best match the patient (hybrid TF-IDF + MiniLM search).
2. Reorders those with a cross-encoder we fine-tuned on TREC 2021 relevance labels.
3. Has a LoRA fine-tuned Qwen2.5-1.5B model read the top trials and estimate whether the patient is eligible, excluded or not relevant, then moves the likely eligible trials to the top.
4. Shows a short patient summary and, on request, a step-by-step explanation for any trial.

We built and evaluated it on the TREC Clinical Trials Track 2021 (training and tuning) and 2022 (test only). It is a research demo, not medical advice.

## Quick Start
Full instructions are in [SETUP.md](SETUP.md). The short version, on a GPU machine:

    pip install -r requirements.txt
    python -m src.retrieval.retrieve "58 year old woman with type 2 diabetes and stage 3 kidney disease"
    USE_HUB_KERNELS=NO python -u -m src.app.app --share

The first command searches from the terminal and prints the top 10 trials. The second starts the web app and prints a public link. The fine-tuned cross-encoder is not in the repo because of its size; SETUP.md says where to download it.

## Video Links
- Demo video: https://drive.google.com/file/d/1hEEOUgQ1JKrFGDiDus4dmYkJ6uBtgvsN/view?usp=sharing
- Technical walkthrough: https://drive.google.com/file/d/1SQwRXdaQP_fQ3T5c7svcbWrDwC7kI8FT/view?usp=sharing

## Evaluation
All tuning and training used TREC 2021. TREC 2022 (50 patients) was used only for the final numbers below. Labels are 0 not relevant, 1 excluded, 2 eligible.

### Retrieval (2022 test set)
nDCG@10 uses the graded labels. P@10 and Recall@100 count excluded and eligible trials as relevant.

| System | nDCG@10 | P@10 | Recall@100 |
|---|---|---|---|
| TF-IDF (stop words + sublinear tf) | 0.445 | 0.538 | 0.295 |
| PubMedBERT (mean pooling) | 0.119 | 0.136 | 0.073 |
| MedCPT (query/article encoders) | 0.287 | 0.332 | 0.158 |
| MiniLM (all-MiniLM-L6-v2) | 0.469 | 0.562 | 0.325 |
| Hybrid TF-IDF + MiniLM (w = 0.5) | 0.528 | 0.632 | 0.359 |
| Hybrid + MS MARCO cross-encoder (not fine-tuned) | 0.442 | 0.540 | 0.359 |
| **Hybrid + fine-tuned cross-encoder** | **0.569** | **0.658** | 0.359 |

- The general-purpose MiniLM beat both medical models, and combining it with TF-IDF helped more than either alone.
- The off-the-shelf web-search cross-encoder made results worse. Fine-tuning it on 60 TREC 2021 patients turned it into the best step (+0.041 nDCG@10 over hybrid).
- The fine-tuned reranker helped 28 of 50 test patients and hurt 21. The worst patients describe symptoms without naming the diagnosis (for example sarcoidosis or Meniere's disease), so the right trials never reach the candidate list.
- Note length did not matter (r = 0.07 between length and nDCG@10).

Notebooks: `notebooks/01_tfidf_baseline.ipynb` to `05_analysis.ipynb`. Run files: `data/results/`.

### Eligibility classifier (150 balanced 2022 patient-trial pairs)
| Method (Qwen2.5-1.5B-Instruct) | Accuracy | Macro-F1 |
|---|---|---|
| Majority baseline | 0.333 | 0.167 |
| Zero-shot | 0.340 | 0.209 |
| Zero-shot + calibration | 0.420 | 0.423 |
| Few-shot + calibration | 0.467 | 0.471 |
| Chain-of-thought | 0.347 | 0.335 |
| **LoRA fine-tuned on 2021** | **0.520** | **0.484** |

Details: `docs/eligibility_iterations.md`, `docs/error_analysis.md`.

### End to end (2022, re-ranking the top 20 retrieved trials)
"Eligible" columns count only trials the patient is eligible for.

| System | nDCG@10 | P@10 | Eligible nDCG@10 | Eligible P@10 |
|---|---|---|---|---|
| Hybrid | 0.528 | 0.632 | 0.405 | 0.388 |
| Hybrid + eligibility | 0.585 | 0.670 | **0.496** | **0.480** |
| Hybrid + cross-encoder | 0.569 | 0.658 | 0.462 | 0.436 |
| Hybrid + cross-encoder + eligibility | **0.585** | **0.680** | 0.481 | 0.466 |
| Hybrid + true labels (upper bound) | 0.786 | 0.796 | 0.722 | 0.644 |

Eligibility re-ranking adds about one more eligible trial to each patient's top 10. Details: `docs/end_to_end.md`.

## Individual Contributions
- **[Lydia Jung]: retrieval.** TF-IDF baseline and tuning, dense retrieval with three embedding models, hybrid search, cross-encoder reranking and fine-tuning, retrieval error analysis, and the `src/retrieval` search module used by the app (notebooks 01–05, `src/retrieval/`, `tests/test_retrieval.py`).
- **[Diya Jain]: eligibility and app.** Data loaders, zero-shot, calibrated, few-shot and chain-of-thought prompting, patient extraction, LoRA fine-tuning, eligibility error analysis, end-to-end evaluation and the Gradio web app (`src/eligibility/`, `src/app/`, `docs/`).
