# Eligibility classifier: improvement log

Each iteration records what we tried, what we measured, what we changed next, and why.

**Task:** given a patient description and one clinical trial, predict the TREC CT label: `eligible`, `excluded` or `not_relevant`.
**Test set:** a balanced sample of TREC CT 2022 judged pairs (seed 0). It's the same pairs for every iteration, so differences come from the method, not the data.
**Metrics:** accuracy, macro-F1 and per-class F1 (see `src/eligibility/evaluate.py`).
**Baseline:** always predict the most common 2021 label (`not_relevant`), which gives accuracy 0.333 and macro-F1 0.167 on any balanced sample.

| Iteration | Method | Model | Test pairs | Accuracy | Macro-F1 | Seconds/pair | Results file |
|---|---|---|---|---|---|---|---|
| — | Majority baseline | — | 150 | 0.333 | 0.167 | — | — |
| 0 | Zero-shot, generated answer | Qwen2.5-0.5B-Instruct (laptop, MPS) | 30 | 0.333 | 0.167 | 0.62 | `data/results/zero_shot_Qwen2.5-0.5B-Instruct_2022_n10_s0.csv` |
| 1 | Zero-shot, generated answer | Qwen2.5-1.5B-Instruct (GPU) | 30 | 0.367 | 0.265 | 0.12 | `data/results/zero_shot_Qwen2.5-1.5B-Instruct_2022_n10_s0.csv` |
| 1b | Same as 1, larger sample | Qwen2.5-1.5B-Instruct (GPU) | 150 | 0.340 | 0.209 | 0.11 | `data/results/zero_shot_Qwen2.5-1.5B-Instruct_2022_n50_s0.csv` |
| 2 | Zero-shot label scoring + calibration | *pending* | | | | | |

## Iteration 0: zero-shot, 0.5B model
- **Tried:** the trial-level zero-shot prompt (`src/eligibility/zero_shot.py`) with Qwen2.5-0.5B-Instruct and greedy decoding.
- **Measured:** the model answered `eligible` for all 30 pairs. Every reply parsed cleanly, so the failure is the model, not the parser. Scores equal the majority baseline.
- **Conclusion:** the model has a strong **label bias**. It picks one default answer instead of comparing the patient with the criteria.
- **Next:** try a larger model from the same family.

## Iteration 1: zero-shot, 1.5B model
- **Changed:** the model only (0.5B to 1.5B). Same prompt and same 30 pairs.
- **Measured:** macro-F1 rose from 0.167 to 0.265, but the bias moved: the model answered `excluded` for 27 of 30 pairs and never `not_relevant`.
- **Next:** 30 pairs is too few to trust a 0.1 difference (one extra correct answer moves accuracy by 0.033), so rerun on 150.

## Iteration 1b: same model, 150 pairs
- **Measured:** macro-F1 0.209. The 30-pair estimate (0.265) was optimistic.
  - The model answered `excluded` for 143 of 150 pairs and never predicted `not_relevant`.
  - When it did say `eligible`, it was right 4 of 7 times, so there's weak real signal.
- **Interpretation:**
  - A bigger model alone doesn't fix the bias.
  - The model also seems to confuse "this trial is the wrong one for this patient" (TREC `not_relevant`) with "the patient fails a criterion" (TREC `excluded`).
- **Decision:** from now on, compare methods on the 150-pair sample.
- **Next:** iteration 2. Read the model's probability for each label instead of its generated word, and correct its constant label preference using 2021 development data. This is calibration, following Zhao et al., *Calibrate Before Use*, ICML 2021.

## Iteration 2: label scoring + calibration
*Pending results.*
