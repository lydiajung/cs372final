# Attribution

## Datasets
- **TREC Clinical Trials Track 2021 and 2022**: patient topics and expert relevance judgments (qrels). 2021 topics/qrels and 2022 topics are loaded with [`ir_datasets`](https://ir-datasets.com/clinicaltrials.html); 2022 qrels are downloaded from NIST (https://trec.nist.gov/data/trials/qrels2022.txt).
- **ClinicalTrials.gov**: trial records. The 2021 snapshot is used through `ir_datasets` for final results. During development, individual trials are fetched from the public ClinicalTrials.gov API v2 (https://clinicaltrials.gov/api/v2), which returns the current version of each record.

## Pretrained models
- **Qwen2.5-0.5B-Instruct** (Qwen team, Alibaba; Apache 2.0) via Hugging Face `transformers`, used for zero-shot eligibility classification.

## Libraries
`ir_datasets`, `pandas`, `torch`, `transformers`, `accelerate`, `scikit-learn`, `requests`, `pytest`.

## AI development tools

### Eligibility assessment (`src/eligibility/`, `tests/`)
Tool: **Claude Code (Claude Opus 5.5)**, used as a pair programmer.

| File | What was AI-generated | What we reviewed / changed |
|---|---|---|
| `src/eligibility/data.py` | Topic/qrels loaders, balanced pair sampling, trial loading from `ir_datasets` or the ClinicalTrials.gov API with a local cache | Verified label counts against the official qrels; found that `ir_datasets` lacks 2022 qrels, so we added the NIST download |
| `src/eligibility/llm.py` | `LocalLLM` wrapper (chat template, greedy decoding, device selection) | Picked a 0.5B model to fit laptop disk/RAM; checked determinism |
| `src/eligibility/zero_shot.py` | Zero-shot prompt with TREC label definitions, label parser | Added handling of negations ("not eligible" → excluded) and tests |
| `src/eligibility/evaluate.py` | Accuracy, macro-F1, confusion matrix, majority baseline | — |
| `src/eligibility/run_zero_shot.py` | Command-line experiment runner | — |
| `tests/test_eligibility.py` | Unit tests for parser, prompt, sampling, metrics | — |

Every AI-generated file carries an attribution comment at the top. *(To be expanded as the project progresses: what we had to debug, fix or rework.)*

### Retrieval (`src/retrieval/`)
*(Partner 1 to fill in.)*
