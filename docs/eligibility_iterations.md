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
| 2a | Zero-shot label scoring, no calibration | Qwen2.5-1.5B-Instruct (GPU) | 150 | 0.340 | 0.209 | 0.16 | `data/results/label_scoring_zero_shot_Qwen2.5-1.5B-Instruct_2022_n50_s0.csv` (`pred_raw`) |
| 2b | Zero-shot label scoring + calibration | Qwen2.5-1.5B-Instruct (GPU) | 150 | 0.420 | 0.423 | 0.16 | same file (`pred_calibrated`) |
| 3a | Few-shot (3 examples from 2021), raw | Qwen2.5-1.5B-Instruct (GPU) | 150 | 0.413 | 0.385 | 0.46 | `data/results/label_scoring_few_shot_Qwen2.5-1.5B-Instruct_2022_n50_s0.csv` |
| **3b** | **Few-shot + calibration** | Qwen2.5-1.5B-Instruct (GPU) | 150 | **0.467** | **0.471** | 0.46 | same file (`pred_calibrated`) |
| 3c | Chain-of-thought, raw | Qwen2.5-1.5B-Instruct (GPU) | 150 | 0.347 | 0.335 | 3.65 | `data/results/label_scoring_cot_Qwen2.5-1.5B-Instruct_2022_n50_s0.csv` |
| 3d | Chain-of-thought + calibration | Qwen2.5-1.5B-Instruct (GPU) | 150 | 0.327 | 0.322 | 3.65 | same file (`pred_calibrated`) |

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
- **Changed:**
  - **Scoring:** instead of parsing generated text, read the model's probability for each of the three labels (`LocalLLM.score_options`).
  - **Calibration:** divide out the model's average label preference, estimated on 150 balanced TREC **2021** pairs (`src/eligibility/calibration.py`). Same prompt, model and 150 test pairs as iteration 1b.
- **Measured the bias directly.** On 2021, the model's average label probabilities were `excluded` 0.743, `not_relevant` 0.161 and `eligible` 0.096. That's the "excluded" default seen in iterations 1 and 1b, now as a number.
- **Sanity check:** without calibration (2a), scoring gives exactly the same predictions as generation in 1b (same confusion matrix). So scoring reads the same model decision; the gain below comes from calibration alone.
- **Result (2b):** macro-F1 rose from 0.209 to **0.423** (2.5× the baseline), and accuracy from 0.340 to **0.420**. All three labels are now predicted, with balanced per-class F1: not_relevant 0.42, excluded 0.41, eligible 0.44.

  ```
                     pred_not_relevant  pred_excluded  pred_eligible
  true_not_relevant                 20             29              1
  true_excluded                     15             26              9
  true_eligible                     10             23             17
  ```
- **Remaining errors:**
  - **Excluded versus eligible is still hard:** 23 eligible patients were predicted `excluded`. Telling these apart needs criterion-by-criterion reasoning, which one trial-level question doesn't force.
  - **Not relevant versus excluded:** 29 not-relevant pairs were predicted `excluded`, so the model still struggles to recognise a trial about a different condition.
  - The model almost never confuses `not_relevant` with `eligible` (1 case), so the coarse signal it does have is sensible.
- **Caveats:**
  - **Sample size:** 150 test pairs. An accuracy of 0.42 against a chance level of 0.333 is about 2 standard errors above chance.
  - **Class balance:** the prior is estimated on a *balanced* 2021 sample. Real candidate lists are mostly `not_relevant`, so in the app the calibration would need refitting on realistic proportions.
- **Next:**
  - few-shot and chain-of-thought prompts (in-context learning);
  - criterion-level judging, which targets the excluded-versus-eligible confusion;
  - LoRA fine-tuning on 2021.

## Iteration 3: in-context learning (few-shot and chain-of-thought)
- **Changed:** the prompt only. The model, label scoring, the 2021 calibration procedure and the 150 test pairs are identical to iteration 2 (`src/eligibility/few_shot.py`, `run_label_scoring.py --prompt ...`).
  - **Few-shot:** three solved TREC 2021 examples come before the question, one per label, each from a different patient: eligible = topic 33/NCT01746602, excluded = topic 11/NCT00506103, not relevant = topic 49/NCT02912065. These pairs are removed from the calibration set.
  - **Chain-of-thought (CoT):** the model first writes up to 5 sentences of reasoning (the patient's condition, whether the trial studies it, which criteria fail), then the three labels are scored as the answer to a follow-up question. CoT was calibrated on 90 pairs from 2021 instead of 150, because generation is slow.
- **Measured: few-shot helped.**
  - **The examples alone reduced the label bias:** the prior on `excluded` fell from 0.743 (zero-shot) to 0.55, and uncalibrated macro-F1 rose from 0.209 to 0.385.
  - **Calibration still adds on top:** **0.471 macro-F1, 0.467 accuracy**, the best so far. Eligible recall improved from 17 to 21 of 50.
  - **Cost:** about 3× slower (0.46 s against 0.16 s per pair), because the prompt is 3–4× longer (median 1,858 tokens against 526).
- **Measured: chain-of-thought hurt.**
  - **Macro-F1 0.335 raw and 0.322 calibrated, chance level.**
  - After reasoning, predictions are spread almost evenly over the three labels whatever the true label (for example 24 of 50 not-relevant pairs became `eligible`). The 1.5B model's reasoning is often confidently wrong, and the final answer follows the reasoning.
  - This matches Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models* (NeurIPS 2022), who found that CoT gains appear only in much larger models and that small models can get worse.
  - It is also 8× slower than few-shot (3.65 s per pair).
- **Decision:**
  - Use **few-shot + calibration** as the best prompting method.
  - Don't use CoT reasoning for classification. It can still serve as a *displayed explanation* in the app if clearly labelled as model-generated.
- **Next:** iteration 4, LoRA fine-tuning on 2021 pairs (training instead of prompting).
