# Attribution

## Datasets
- **TREC Clinical Trials Track 2021 and 2022**: patient topics and expert relevance judgments (qrels). 2021 topics/qrels and 2022 topics are loaded with [`ir_datasets`](https://ir-datasets.com/clinicaltrials.html); 2022 qrels are downloaded from NIST (https://trec.nist.gov/data/trials/qrels2022.txt).
- **ClinicalTrials.gov**: trial records. The 2021 snapshot is used through `ir_datasets` for final results. During development, individual trials are fetched from the public ClinicalTrials.gov API v2 (https://clinicaltrials.gov/api/v2), which returns the current version of each record.

## Pretrained models
- **Qwen2.5-0.5B-Instruct** and **Qwen2.5-1.5B-Instruct** (Qwen team, Alibaba; Apache 2.0) via Hugging Face `transformers`, used for zero-shot eligibility classification.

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
| `src/eligibility/llm.py` | `LocalLLM` wrapper (chat template, greedy decoding, device selection); `score_options` for label log-probabilities | Picked a 0.5B model to fit laptop disk/RAM; checked determinism |
| `src/eligibility/zero_shot.py` | Zero-shot prompt with TREC label definitions, label parser, `ZeroShotScorer` | Added handling of negations ("not eligible" → excluded) and tests |
| `src/eligibility/evaluate.py` | Accuracy, macro-F1, confusion matrix, majority baseline | — |
| `src/eligibility/run_zero_shot.py` | Command-line experiment runner | — |
| `src/eligibility/calibration.py` | Label-prior fitting and calibration | — |
| `src/eligibility/run_label_scoring.py` | Runner for label scoring with and without calibration, for zero-shot, few-shot and chain-of-thought prompts | — |
| `src/eligibility/lora.py` | LoRA SFT: example encoding with prompt-masked loss, padding collate, LoRA model setup, hand-written training loop (gradient accumulation, clipping, warm-up + cosine schedule, early stopping), validation metrics, training-curve plot | — |
| `src/eligibility/run_lora.py` | Patient-level 2021 train/validation split, training run, evaluation on the 2022 test pairs | — |
| `src/eligibility/error_analysis.py` | Confusion-matrix figure for the three main methods and export of all LoRA errors for manual review | — |
| `src/eligibility/end_to_end.py` | End-to-end evaluation: re-ranks the retrieval partner's top-20 by expected gain 2·P(eligible)+P(excluded), 2×2 ablation, oracle upper bound, metrics via the partner's `evaluate_run` | — |
| `src/app/pipeline.py` | Demo pipeline: retrieval → LoRA eligibility scoring → re-ranking, patient summary (schema extraction), CoT explanation | — |
| `src/app/app.py` | Gradio user interface for the demo | — |
| `tests/test_app.py` | Pipeline tests with fake retriever and scorer | — |
| `src/eligibility/few_shot.py` | Few-shot example selection from TREC 2021, few-shot prompt, chain-of-thought prompt and two-step CoT scorer | — |
| `src/eligibility/extraction.py` | Three extraction prompt designs, JSON parsing/normalization, condition matching and scoring | — |
| `src/eligibility/run_extraction.py` | Labeling-sheet generator and prompt-design comparison runner | — |
| `tests/test_eligibility.py` | Unit tests for parser, prompt, sampling, metrics, calibration, extraction | — |
| `docs/eligibility_iterations.md` | First draft of the improvement log from our experiment results | — |
| `docs/end_to_end.md` | First draft of the end-to-end write-up from our results | — |
| `docs/error_analysis.md` | First draft of the error analysis: error counts, grouping of failure causes from reading the wrong cases, proposed fixes | *To do: eligibility owner checks the grouped examples against `lora_errors_for_review.csv`* |
| `docs/extraction_prompts.md` | First draft of the extraction write-up from our results and error analysis | Labels corrected by hand after the analysis (topics 46, 52, 54) |

Every AI-generated file carries an attribution comment at the top. *(To be expanded as the project progresses: what we had to debug, fix or rework.)*

### Retrieval (`src/retrieval/`)
*(Partner 1 to fill in.)*
