# Attribution

## Datasets
- **TREC Clinical Trials Track 2021 and 2022**: patient topics and expert relevance judgments (qrels). 2021 topics/qrels and 2022 topics are loaded with [`ir_datasets`](https://ir-datasets.com/clinicaltrials.html); 2022 qrels are downloaded from NIST (https://trec.nist.gov/data/trials/qrels2022.txt).
- **ClinicalTrials.gov**: trial records. The 2021 snapshot is used through `ir_datasets` for final results. During development, individual trials are fetched from the public ClinicalTrials.gov API v2 (https://clinicaltrials.gov/api/v2), which returns the current version of each record.

## Pretrained models
- **Qwen2.5-0.5B-Instruct** and **Qwen2.5-1.5B-Instruct** (Qwen team, Alibaba; Apache 2.0) via Hugging Face `transformers`, used for zero-shot eligibility classification.
- **all-MiniLM-L6-v2** (`sentence-transformers/all-MiniLM-L6-v2`, Apache 2.0): dense retrieval embeddings. Reimers and Gurevych, *Sentence-BERT*, EMNLP 2019; Wang et al., *MiniLM*, NeurIPS 2020.
- **PubMedBERT** (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`, MIT): compared as a medical embedding model. Gu et al., *Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing*, ACM HEALTH 2021.
- **MedCPT** (`ncbi/MedCPT-Query-Encoder`, `ncbi/MedCPT-Article-Encoder`): compared as a medical retrieval model. Jin et al., *MedCPT*, Bioinformatics 2023.
- **ms-marco-MiniLM-L-6-v2** (`cross-encoder/ms-marco-MiniLM-L-6-v2`, Apache 2.0): starting point for our reranker, which we fine-tuned on TREC 2021 labels (`models/cross_encoder_trialmatch`).

## Methods from published work
- **Contextual calibration**: Zhao, Wallace, Feng, Klein and Singh, *Calibrate Before Use: Improving Few-Shot Performance of Language Models*, ICML 2021. Our `src/eligibility/calibration.py` follows its idea of dividing out a model's label prior, but estimates the prior from real 2021 development pairs instead of a content-free input.

- **Chain-of-thought prompting**: Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*, NeurIPS 2022. Our CoT prompt (`src/eligibility/few_shot.py`) follows the idea of asking for step-by-step reasoning before the answer.
- **LoRA**: Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022, via the Hugging Face `peft` library.

## Hand-labeled data
- `data/extraction_gold.csv`: age, sex and conditions for 15 TREC CT 2021 patient notes, **labeled by hand by the eligibility owner** (not AI-generated). Used to score the extraction prompts.

## Libraries
`ir_datasets`, `pandas`, `torch`, `transformers`, `accelerate`, `scikit-learn`, `requests`, `pytest`, `peft` (LoRA), `matplotlib`, `gradio` (web demo).

## AI development tools

### Eligibility assessment (`src/eligibility/`, `tests/`)
Tool: **Claude Code (Claude Opus 5.5)**, used as a pair programmer.

| File | What was AI-generated | What we reviewed / changed |
|---|---|---|
| `src/eligibility/data.py` | Topic/qrels loaders, balanced pair sampling, trial loading from `ir_datasets` or the ClinicalTrials.gov API with a local cache | Verified label counts against the official qrels; found that `ir_datasets` lacks 2022 qrels, so we added the NIST download |
| `src/eligibility/llm.py` | `LocalLLM` wrapper (chat template, greedy decoding, device selection); `score_options` for label log-probabilities | Picked a 0.5B model to fit laptop disk/RAM, then moved to 1.5B on the GPU; checked determinism. The first `score_options` computed vocabulary logits for the whole prompt and froze the laptop; it was rewritten to apply the output layer only at the label positions (same scores, checked by hand) |
| `src/eligibility/zero_shot.py` | Zero-shot prompt with TREC label definitions, label parser, `ZeroShotScorer` | Added handling of negations ("not eligible" → excluded) and tests |
| `src/eligibility/evaluate.py` | Accuracy, macro-F1, confusion matrix, majority baseline | Checked the metrics on small hand-made examples (tests); added the majority baseline so every method has a floor to beat |
| `src/eligibility/run_zero_shot.py` | Command-line experiment runner | Ran it on OnDemand; after the 0.5B model predicted one label for almost every pair we switched to 1.5B and scaled up from 30 to 150 pairs |
| `src/eligibility/calibration.py` | Label-prior fitting and calibration | Decided to fit the prior on 2021 pairs only, so the 2022 test set is never used for tuning |
| `src/eligibility/run_label_scoring.py` | Runner for label scoring with and without calibration, for zero-shot, few-shot and chain-of-thought prompts | Ran all three prompts on the same 150 pairs; the CoT run looked stuck because of output buffering, fixed by running with `python -u` |
| `src/eligibility/lora.py` | LoRA SFT: example encoding with prompt-masked loss, padding collate, LoRA model setup, hand-written training loop (gradient accumulation, clipping, warm-up + cosine schedule, early stopping), validation metrics, training-curve plot | Added fp16 mixed precision with a gradient scaler after the RTX 2080 Ti turned out not to support bf16; added saving of the history and best adapter at every evaluation after a GPU session ran out mid-training |
| `src/eligibility/run_lora.py` | Patient-level 2021 train/validation split, training run, evaluation on the 2022 test pairs | Reduced the default run to fit a GPU session; added `--eval-only` and `--from-log` to evaluate the saved best checkpoint (step 45) and rebuild the curves after the session ended at step 75 |
| `src/eligibility/error_analysis.py` | Confusion-matrix figure for the three main methods and export of all LoRA errors for manual review | Ran it locally from the saved predictions (plotting failed on OnDemand because of a NumPy 2 / matplotlib conflict) |
| `src/eligibility/end_to_end.py` | End-to-end evaluation: re-ranks the retrieval partner's top-20 by expected gain 2·P(eligible)+P(excluded), 2×2 ablation, oracle upper bound, metrics via the partner's `evaluate_run` | Pre-cached the 1,553 candidate trials so the GPU run did not wait on the API; ran it on a P100 after reinstalling PyTorch; added the oracle rows to measure how much of the possible gain we get |
| `src/app/pipeline.py` | Demo pipeline: retrieval → LoRA eligibility scoring → re-ranking, patient summary (schema extraction), CoT explanation | Chose to show CoT only as an optional explanation, not for the decision, because it lowered accuracy in iteration 3 |
| `src/app/app.py` | Gradio user interface for the demo | Tested in the browser with several patients; fixed squeezed table columns, criteria shown as a code block, and missing conditions after reviewing screenshots; added the note explaining the ranking order |
| `tests/test_app.py` | Pipeline tests with fake retriever and scorer | Run locally with the rest of the suite |
| `src/eligibility/few_shot.py` | Few-shot example selection from TREC 2021, few-shot prompt, chain-of-thought prompt and two-step CoT scorer | Checked that examples come only from 2021; kept CoT in the results even though it was worse, as a documented negative result |
| `src/eligibility/extraction.py` | Three extraction prompt designs, JSON parsing/normalization, condition matching and scoring | Asked for a fourth design that spells out abbreviations; its first examples (CHF, COPD) appeared in our test notes, so we replaced them with MS and SLE to avoid leakage; added handling for conditions returned as objects |
| `src/eligibility/run_extraction.py` | Labeling-sheet generator and prompt-design comparison runner | Labeled the 15 notes by hand; added `--rescore` to re-score saved replies after correcting labels |
| `tests/test_eligibility.py` | Unit tests for parser, prompt, sampling, metrics, calibration, extraction, few-shot/CoT, LoRA encoding, end-to-end re-ranking | Run before every push |
| `docs/eligibility_iterations.md` | First draft of the improvement log from our experiment results | Checked every number against the result CSVs in `data/results/` |
| `docs/end_to_end.md` | First draft of the end-to-end write-up from our results | Checked the numbers against `data/results/e2e_metrics_top20.csv`; removed a timing claim we had not measured |
| `docs/error_analysis.md` | First draft of the error analysis: error counts, grouping of failure causes from reading the wrong cases, proposed fixes | Read the examples for each in `lora_errors_for_review.csv`, highest-confidence first. Checked the age violations for cause C against each trial's criteria and the health-volunteer trials for cause A. Reworded cause A so it describes how the TREC labels define "excluded", rather than calling it a model mistake. I marked the eligible --> not relevant cases we couldn't link to the note as possible label noise, and said they still count in the metrics. |
| `docs/extraction_prompts.md` | First draft of the extraction write-up from our results and error analysis | Labels corrected by hand after the analysis (topics 46, 52, 54) |

Every AI-generated file carries an attribution comment at the top.

**What we had to debug or change**
- **Missing test labels:** `ir_datasets` has no 2022 qrels, so we added a download from NIST.
- **Label bias:** the prompted model predicted almost the same label for every pair (macro-F1 0.21). We stopped parsing generated text, scored each label's log-probability instead, and calibrated with a prior fitted on 2021 (0.42).
- **Laptop crash:** the first label-scoring code built a vocabulary-sized output for every prompt position (over 1 GB per option) and froze the laptop. It was rewritten to compute the output layer only where needed. After that, all model runs moved to Duke OnDemand.
- **Test leakage:** our first "spell out abbreviations" prompt used examples (CHF, COPD) that appear in the hand-labeled test notes. We replaced them with examples that don't.
- **GPU problems on OnDemand:**
  - the RTX 2080 Ti has no bf16, so we added fp16 with a gradient scaler;
  - `transformers` 5 tried to download optional "hub kernels" and crashed, fixed with `USE_HUB_KERNELS=NO`;
  - a session ended at step 75 of 150, so we added checkpointing and evaluation from the saved best adapter (step 45);
  - a Tesla P100 was not supported by the installed PyTorch, so we installed the CUDA 12.6 build.
- **Wrong numbers caught in review:**
  - a suspected scoring bug in extraction turned out not to exist (re-scoring gave the same numbers);
  - a timing claim in the end-to-end draft had not been measured and was removed.
- *[DIYA: add anything else you remember fixing or deciding yourself]*

### Retrieval (`notebooks/01`–`05`, `src/retrieval/`, `tests/test_retrieval.py`)
Tool: **Claude Code (Claude Opus 5.5)**, used as a pair programmer. We chose the experiments, ran everything on Duke OnDemand, and checked every result.

| File | What was AI-generated | What we reviewed / changed |
|---|---|---|
| `notebooks/01`–`05` | First drafts of the cells for TF-IDF tuning, dense retrieval, hybrid search, cross-encoder fine-tuning and analysis | Ran and checked all results; Finalized code; chose the next experiment from each result (e.g. MedCPT input-format test, fine-tuning after the off-the-shelf reranker hurt) |
| `src/retrieval/retrieve.py`, `metrics.py` | First draft of `TrialRetriever` search module and metric functions, moved out of the notebooks | Redrafted the functions; hanged the command-line entry point to require a patient description; verified the numbers match the notebooks |
| `tests/test_retrieval.py` | Unit tests with small offline models | Ran on OnDemand (13 passed) |

**Methods and references**
- **TF-IDF:** scikit-learn `TfidfVectorizer` (English stop words, sublinear tf), tuned on 2021 only.
- **Dense retrieval:** mean pooling with the attention mask for MiniLM and PubMedBERT, CLS pooling for MedCPT, cosine similarity. The `compute_embeddings` function is adapted from our course's Homework 6 (RAG).
- **Hybrid search:** per-patient min-max normalization of TF-IDF and MiniLM scores, combined 50/50. The weight was picked with a grid search on 2021.
- **Cross-encoder reranking:** reranking the top 100 with a BERT-style cross-encoder follows Nogueira and Cho, *Passage Re-ranking with BERT*, 2019. The training loop (AdamW, BCE loss, held-out validation, keep the best epoch) follows our course's Homework 5 BERT fine-tuning.
- **Metrics:** nDCG@10 with graded gains (Järvelin and Kekäläinen, *Cumulated gain-based evaluation of IR techniques*, ACM TOIS 2002), P@10 and Recall@100, written by hand in `src/retrieval/metrics.py`. The end-to-end evaluation also uses this file.
- **Task and data:** Roberts et al., *Overview of the TREC 2021 Clinical Trials Track* and *Overview of the TREC 2022 Clinical Trials Track*.

**What we had to debug or change**
- MedCPT scored far below the TREC literature at first. We tried its paper's input format (title and text as a pair), fp32 and both query lengths. It improved slightly but stayed well below MiniLM, so we report it as a negative result.
- The off-the-shelf MS MARCO cross-encoder made rankings worse (0.528 to 0.442 nDCG@10). That's why we fine-tuned it on TREC 2021 labels, using a patient-level 60/15 train/validation split so no patient appears in both.
- Environment issues on Duke OnDemand: notebook working directory, `torch>=2.6` for `transformers`, and a NumPy 2 / matplotlib conflict.
- Missing packages (`peft`, `jinja2`) when running the app.
