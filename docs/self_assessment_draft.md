# Self-assessment draft (for the Gradescope template)

The Machine Learning category is capped at **73 points**, and we may claim **at most 15 items**. The 15 below add up to 93 points, so up to 20 points can be refused without dropping under the cap. Owner: **L** = Lydia, **D** = Diya.

| # | Rubric item | Pts | Owner | Evidence |
|---|---|---|---|---|
| 1 | Developed a RAG system with a custom retrieval pipeline (at least two of: chunking, embedding model selection with comparison, reranking, hybrid search) | 10 | L + D | All three of the last: **embedding comparison** (TF-IDF vs PubMedBERT vs MedCPT vs MiniLM, `notebooks/02_dense_retrieval.ipynb`), **hybrid search** (`notebooks/03_hybrid.ipynb`, `src/retrieval/retrieve.py` `combine_scores`), **reranking** (`notebooks/04_rerank.ipynb`). The retrieved trials are then given to the language model, which reads each one's criteria to generate its eligibility judgment and explanation (`src/app/pipeline.py` `run`, `explain`). Results table: README → Evaluation. |
| 2 | Deployed model as functional web application with user interface | 10 | D | Gradio app `src/app/app.py` + `src/app/pipeline.py`. Run command in SETUP.md §4. Screenshots `docs/figures/app_*.png`; shown in the demo video. |
| 3 | Modified/adapted a transformer language model by fine-tuning for your task | 7 | D | Qwen2.5-1.5B-Instruct fine-tuned on TREC 2021 eligibility pairs: `src/eligibility/lora.py` `train` (line ~200), `src/eligibility/run_lora.py`. Results: `docs/eligibility_iterations.md` Iteration 4 (0.520 accuracy / 0.484 macro-F1, best of all methods). |
| 4 | PEFT (LoRA), stackable on #3 | +3 | D | `src/eligibility/lora.py` `load_lora_model` (rank 16, alpha 32, q/k/v/o projections, about 4M trainable parameters); adapter saved in `models/lora_Qwen2.5-1.5B-Instruct_r16_lr0.0002/`. |
| 5 | Instruction tuning / SFT on a custom instruction-formatted dataset, stackable on #3 | +3 | D | Each 2021 patient–trial pair is formatted as a chat instruction (system prompt + patient + criteria) with the gold label as the assistant reply; loss only on the answer tokens: `src/eligibility/lora.py` `encode_example` (line ~71, `IGNORE_INDEX` masking). |
| 6 | Error analysis with visualization and discussion of failure cases | 7 | D | `docs/error_analysis.md`: confusion matrices for 3 methods (`docs/figures/confusion_matrices.png`), the 72 LoRA errors by type with confidence, four causes with examples, hardest inputs, proposed fixes. Code: `src/eligibility/error_analysis.py`. (Retrieval per-patient analysis: `notebooks/05_analysis.ipynb`, `docs/rerank_per_topic.png`.) |
| 7 | Ablation study varying at least two independent design choices | 7 | D (+ L's runs) | 2×2 of **cross-encoder reranking on/off** × **eligibility re-ranking on/off**, plus an oracle upper bound, same 50 test patients: `docs/end_to_end.md`, `src/eligibility/end_to_end.py`, `data/results/e2e_metrics_top20.csv`. |
| 8 | Compared multiple model architectures or approaches quantitatively with controlled setup | 7 | L + D | **Retrieval:** 7 systems on the same 50 test patients (README table, `docs/results_2022.csv`, `docs/figures/retrieval_ndcg_all.png`). **Eligibility:** baseline, zero-shot, calibrated, few-shot, CoT and LoRA on the same 150 balanced pairs, same model (`docs/eligibility_iterations.md`). |
| 9 | Built multi-stage ML pipeline connecting outputs of one model to inputs of another | 7 | L + D | TF-IDF + MiniLM → cross-encoder → LoRA Qwen eligibility scorer → re-ranking, plus extraction model for the patient summary: `src/app/pipeline.py` `TrialMatchPipeline.run`. |
| 10 | Adapted a pretrained model across substantially different domains | 7 | L | The cross-encoder was trained on MS MARCO **web search**; off the shelf it made clinical-trial ranking worse (0.528 → 0.442 nDCG@10). Fine-tuned on TREC 2021 **patient–trial** labels, it became the best retrieval step (0.569): `notebooks/04_rerank.ipynb`. |
| 11 | Applied in-context learning with few-shot examples or chain-of-thought | 5 | D | `src/eligibility/few_shot.py`: few-shot (one 2021 example per label) raised macro-F1 0.423 → 0.471; chain-of-thought (`CoTScorer`) lowered it to 0.335 at 8× the cost. `docs/eligibility_iterations.md` Iteration 3. |
| 12 | Documented at least two iterations of model improvement | 5 | D | `docs/eligibility_iterations.md`: iterations 0–4, each with what we measured, what we changed and the result (macro-F1 0.167 → 0.209 → 0.423 → 0.471 → 0.484). |
| 13 | Used sentence embeddings for semantic similarity or retrieval | 5 | L | MiniLM / PubMedBERT / MedCPT embeddings with cosine similarity: `notebooks/02_dense_retrieval.ipynb`, `src/retrieval/retrieve.py` `compute_embeddings`. |
| 14 | Systematic hyperparameter tuning on validation data (≥3 configurations) | 5 | L | Hybrid weight grid search on 2021: `notebooks/03_hybrid.ipynb`, `docs/hybrid_weight_2021.png`; TF-IDF settings in `notebooks/01_tfidf_baseline.ipynb`. |
| 15 | Applied regularization (at least two of L1/L2, dropout, early stopping) | 5 | D | All three in LoRA training: LoRA dropout 0.05 (`lora.py` `load_lora_model`, line ~141), weight decay 0.01 in AdamW (line ~223), early stopping on validation loss with patience and best-checkpoint saving (line ~276). |

**Total claimed: 93 (cap 73).**

## Alternates if you want to swap something
These are well supported but worth less:
- **3 points each:**
  - baseline (`evaluate.majority_baseline`, majority 0.333 / 0.167);
  - prompt engineering with 4 designs (`docs/extraction_prompts.md`);
  - training curves (`docs/figures/lora_training_curves.png`);
  - LR scheduling (warm-up + cosine, `lora.py` ~225);
  - gradient clipping / mixed precision / accumulation (`lora.py` ~245);
  - GPU training;
  - patient-level train/val/test split (`run_lora.py` docstring);
  - three or more metrics (accuracy, macro-F1, per-class F1; nDCG@10, P@10, Recall@100);
  - inference time (seconds per pair in `docs/eligibility_iterations.md`);
  - DataLoader with batching and shuffling (`lora.py` ~216);
  - modular code;
  - design decision (CoT vs label scoring: accuracy vs 8× latency);
  - ATTRIBUTION account.
- **5 points:** qualitative + quantitative evaluation (error-analysis case reading + metrics).

## Least certain claims (and fallback)
- **#1 RAG (10):** our generation step is classification plus explanation, not open-ended answers. Worth arguing explicitly in the comment, as above.
- **#10 cross-domain (7):** the grader may count web search → clinical trials as the same task type. The fallback is the lower tier, "fine-tuned a pretrained model (5)"; only one tier may be claimed.

Even if both are refused, the total is 76, still above 73.
