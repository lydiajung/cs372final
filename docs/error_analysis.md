# Error analysis: eligibility classifier

**Models compared:** Qwen2.5-1.5B-Instruct with zero-shot + calibration, few-shot + calibration, and LoRA fine-tuning (the best model).
**Test data:** the same 150 balanced TREC CT 2022 pairs (50 per true label).

- **Figure:** `docs/figures/confusion_matrices.png`
- **Every LoRA mistake** (with patient note, trial and criteria): `data/results/lora_errors_for_review.csv`
- **Code:** `src/eligibility/error_analysis.py`

![Confusion matrices](figures/confusion_matrices.png)

## 1. How the errors moved between methods
| Method | Accuracy | Macro-F1 | F1 not relevant | F1 excluded | F1 eligible |
|---|---|---|---|---|---|
| Zero-shot + calibration | 0.420 | 0.423 | 0.421 | 0.406 | 0.442 |
| Few-shot + calibration | 0.467 | 0.471 | 0.472 | 0.441 | 0.500 |
| LoRA fine-tuned | 0.520 | 0.484 | **0.671** | **0.293** | 0.487 |

- **The prompted models** over-predict `excluded`: their middle column is the darkest. They rarely recognise an off-topic trial (20–21 of 50 not-relevant pairs correct).
- **The fine-tuned model** learned to spot off-topic trials (47/50), but now sends **29 of 50 truly excluded pairs to `not_relevant`**.

The `excluded` / `not_relevant` boundary is where every method struggles. Only *which side* it errs on changes.

## 2. LoRA's 72 mistakes, by type
| True → predicted | Count | Mean confidence |
|---|---|---|
| excluded → not_relevant | 29 | 0.73 |
| eligible → excluded | 17 | 0.48 |
| eligible → not_relevant | 14 | 0.74 |
| excluded → eligible | 9 | 0.54 |
| not_relevant → excluded | 3 | 0.43 |

**Confidence tells you something:** the model is fairly sure when it says `not_relevant` wrongly (0.73–0.74), but unsure when it confuses eligible with excluded (0.48–0.54). A confidence threshold in the app can flag the second kind as "needs human review".

## 3. Why the model fails: four causes
We read the wrong cases (highest-confidence first in each group) and grouped them by cause. The counts for causes A and C come from simple text checks; causes B and D are illustrated with representative cases rather than counted exhaustively.

### A. The labels draw the "excluded" line differently from our prompt (most excluded → not_relevant errors)
- **What the prompt says:** our prompt defines `excluded` as "the patient has the condition the trial studies but fails a criterion". That's our reading of the TREC label description.
- **What the labels show:** many 2022 pairs labelled `excluded` are trials for a **different population**, where the patient fails an inclusion criterion:
  - topic 35 (a 43-year-old woman with painful menstrual cycles) vs a trial of *glucose and cognition in healthy young/elderly adults and Parkinson's disease*;
  - topic 32 (a man with azoospermia) vs an *HIV vaccine trial in healthy volunteers*;
  - topic 10 (a 19-year-old woman with a wrist ganglion) vs an *HIV-prevention app for male couples*.
- **At least 5 of the 29 are healthy-volunteer trials** (the word "healthy" appears in the title or criteria).

**Why it fails:** the assessors judged "could this patient enrol?" (no → excluded), while the model, like our prompt, judges "is this trial about the patient's condition?" (no → not relevant). This boundary is ambiguous *in the data itself*, which explains why every method struggles with it.

### B. The diagnosis is implied, not named (many eligible → not_relevant errors)
TREC 2022 patient notes describe a **presentation** (symptoms, exam, tests) and leave the diagnosis unstated. Relevant trials are about that unstated diagnosis.
- **Topic 16:** arthralgias, tender nodules on the legs and hepatomegaly, a picture suggesting sarcoidosis, which the note never names. The model calls *Antibody Response to Influenza Vaccine in Patients With Sarcoidosis* and an EBUS-biopsy trial for mediastinal lesions `not_relevant`.
- **Topic 20:** a groin bulge that grows when coughing, i.e. an inguinal hernia, not named. The model misses *MRI Findings in Inguinal Hernia* (confidence 0.49).

**Why it fails:** the 1.5B model matches words between note and trial; it doesn't infer the diagnosis first. This is also why the extraction step (`docs/extraction_prompts.md`) is told to list only *named* diagnoses.

Some eligible → not_relevant cases we couldn't connect to the note at all (e.g. topic 20 vs an aortic counterpulsation trial for ischemic heart disease), so some may be **label noise**. We don't count those as model errors in the discussion, but they remain in the metrics.

### C. Numeric criteria are ignored (excluded → eligible)
The model matches the condition and overlooks a hard number. **At least 3 of the 9** are clear **age** violations:
- topic 7: a 3-year-old with achondroplasia vs a trial requiring **≥ 5 years**;
- topic 5: a 23-year-old with syncope vs **age ≥ 30**;
- topic 9: a 67-year-old vs an age range of **20–60**.

**Why it fails:** comparing numbers is unreliable for small language models. This is exactly what a **rule check on extracted age** (`schema` extraction, 14/15 ages correct) would catch, and it's the strongest argument for adding that check in future work.

### D. The note doesn't contain the information (eligible → excluded, low confidence)
The trial matches the patient's condition, but some criteria can't be checked from the note:
- topic 47 vs a rosacea trial needing a clinician erythema score of about 3;
- topic 48 vs a hemophilia A trial needing "overweight or obese BMI" (weight given, height not).

The model leans towards `excluded` with low confidence (mean 0.48). A human screener would answer "unclear, missing information". Our three-label task has no such option.

## 4. Which inputs are hardest
1. **Trials for healthy volunteers or other populations,** where the label depends on reading inclusion criteria, not the topic (cause A).
2. **Notes whose diagnosis must be inferred** from symptoms (cause B). This is the 2022 topic style, harder than notes that name the condition.
3. **Criteria with numeric thresholds** (age, scores, BMI) (causes C and D).

## 5. What would fix it
- **Make the task match the labels:** rewrite the label definition in the prompt and training data so `excluded` means "the patient fails an inclusion criterion or meets an exclusion criterion", whatever the topic. This targets cause A, the largest error group.
- **Infer the diagnosis first** (cause B): a first step asking for the most likely diagnosis, then matching trials against it.
- **Check age with rules, not the language model** (cause C): use the extracted age and the trial's minimum and maximum age.
- **Add an "unclear / missing information" output** for cause D, shown to the user rather than forced into a label.
- **Finish training:** the LoRA run stopped at 75 of 150 steps (session limit).
