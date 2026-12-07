# End-to-end evaluation: does eligibility scoring improve the ranking?

**Question.** Retrieval (Partner 1) ranks trials by how *related* they are to the patient. Does re-ranking those trials with the eligibility model (Partner 2) put more trials the patient can actually join near the top?

**Setup**
- **Patients:** all 50 TREC Clinical Trials 2022 patients (test year; nothing from 2022 was used for training or for choosing settings).
- **Candidates:** the top 20 trials per patient from two saved retrieval runs by Partner 1:
  - `hybrid`: TF-IDF + MiniLM;
  - `hybrid + cross-encoder`: the same, then re-ordered by the fine-tuned cross-encoder.
- **Eligibility model:** the LoRA fine-tuned Qwen2.5-1.5B (`models/lora_Qwen2.5-1.5B-Instruct_r16_lr0.0002`, the best model in `eligibility_iterations.md`). It scores every (patient, trial) pair, 2,000 pairs in total.
- **Re-ranking rule:** sort each patient's 20 trials by the *expected TREC gain*, `2·P(eligible) + 1·P(excluded)`. TREC scores an eligible trial 2, an excluded trial 1 and a not-relevant trial 0, so this order maximises the expected nDCG.
- **Metrics:** computed with Partner 1's `src/retrieval/metrics.evaluate_run`, so they match the retrieval write-up.
  - nDCG@10 and P@10 with the official graded labels;
  - **eligible nDCG@10 / P@10**, where only *eligible* trials count. This is what a patient cares about.
- **Oracle:** the same top 20 re-ranked with the *true* labels. This is the best any eligibility model could do with these candidates.
- **Code:** `src/eligibility/end_to_end.py`. Rerun with `python -m src.eligibility.end_to_end` (GPU) or `--metrics-only` (from saved scores). Results: `data/results/e2e_metrics_top20.csv`.

## Results (2x2 ablation + oracle)
| System | nDCG@10 | P@10 | eligible nDCG@10 | eligible P@10 |
|---|---|---|---|---|
| hybrid | 0.528 | 0.632 | 0.405 | 0.388 |
| hybrid + eligibility | 0.585 | 0.670 | **0.496** | **0.480** |
| hybrid + cross-encoder | 0.569 | 0.658 | 0.462 | 0.436 |
| hybrid + cross-encoder + eligibility | **0.585** | **0.680** | 0.481 | 0.466 |
| *hybrid + oracle (true labels)* | *0.786* | *0.796* | *0.722* | *0.644* |
| *hybrid + cross-encoder + oracle* | *0.780* | *0.810* | *0.703* | *0.640* |

## What this shows
1. **Eligibility re-ranking helps both retrieval systems.**
   - **On hybrid:** nDCG@10 goes from 0.528 to 0.585 (+0.057). Eligible P@10 goes from 0.388 to 0.480: on average about **one more eligible trial in each patient's top 10** (3.9 → 4.8).
2. **It helps more than the cross-encoder does.**
   - **Each step alone, starting from hybrid:**
     - the cross-encoder adds +0.040 nDCG@10 and +0.057 eligible nDCG@10;
     - the eligibility model adds +0.057 and +0.091.
   - **Why the eligibility model does better on eligible trials:** the cross-encoder was trained to score *relevance*, while the eligibility model reads the criteria.
3. **The two re-rankers overlap.**
   - **Overall scores:** with both, nDCG@10 (0.585) is the same as eligibility alone.
   - **Eligible-only scores:** with both, they are slightly *lower* than eligibility alone (0.481 vs 0.496).
   - **Likely reason:** both models move the clearly relevant trials up, so after the cross-encoder there is less left for the eligibility model to fix. With these candidates, the cross-encoder adds little once eligibility scoring is used.
4. **There is a lot of room left.**
   - **Hybrid:** a perfect eligibility model would reach nDCG@10 0.786. Ours closes **22%** of the gap ((0.585 − 0.528) / (0.786 − 0.528)).
   - **Hybrid + cross-encoder:** ours closes **8%** of the gap.
   - This matches the classifier results: 0.52 accuracy on balanced pairs, with excluded trials often called not relevant (`error_analysis.md`).

## Limitations
- **Only the top 20 are re-ranked.** The eligibility model can't bring in trials retrieval missed. The oracle rows show the ceiling this sets: eligible P@10 can't exceed about 0.64.
- **Trial text versions differ.**
  - **Eligibility scoring:** trial text comes from the current ClinicalTrials.gov record (`data/trials_api_cache.jsonl`).
  - **TREC assessors:** they judged the 2021 snapshot, and some criteria have changed since.
  - **Retrieval:** it uses the 2021 snapshot from ir_datasets.
- **No significance test yet.**
  - **The size of the sample:** the numbers are means over 50 patients.
  - **A next step:** a per-patient comparison (how many patients improve vs get worse) can be computed from the saved scores (`data/results/e2e_scores_*_top20.csv`) without rerunning the model.
