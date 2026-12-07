# Patient extraction: prompt design comparison (step 4)

**Task:** turn a free-text patient note into `{"age": int, "sex": "male"|"female"|"unknown", "conditions": [...]}`. The structured fields feed transparent age/sex checks against trial criteria, and the app shows the user what was understood.

**Evaluation data:** 15 TREC CT **2021** patient notes (random, seed 0), labelled by hand: `data/extraction_gold.csv`. 2022 notes stay untouched for testing.
- **Labelling rules** (the same rules the prompts state): only diagnoses named in the note; no symptoms or test results; abbreviations written out in full.

**Model:** Qwen2.5-1.5B-Instruct, greedy decoding, GPU.

**Metrics:**
- **valid JSON:** fraction of replies we could parse;
- **age and sex accuracy:** exact match;
- **condition precision, recall and F1:** a predicted and a gold name match if they are equal or one contains the other, one-to-one.

Code: `src/eligibility/extraction.py`, `src/eligibility/run_extraction.py`. Per-note outputs: `data/results/extraction_predictions_Qwen2.5-1.5B-Instruct.csv`.

## Prompt designs
| Design | What the prompt contains |
|---|---|
| `minimal` | One sentence: "Extract the patient's age, sex and medical conditions from this note as JSON." |
| `schema` | The exact JSON schema with types, plus rules: no guessing diagnoses from symptoms, no symptoms or test results, use short names, output only JSON |
| `schema_example` | `schema` plus one worked example (a made-up note, not from TREC) |
| `schema_full_names` | `schema` with "use short names" replaced by "write full names and expand abbreviations". Added **after** error analysis (below). The example abbreviations (MS, SLE) appear in none of the 15 notes, so the prompt gives no answers away. |

## Results (15 notes)
| Design | Valid JSON | Age acc. | Sex acc. | Cond. precision | Cond. recall | Cond. F1 | Seconds/note |
|---|---|---|---|---|---|---|---|
| minimal | 0.733 | 0.400 | 0.733 | 0.500 | 0.516 | **0.508** | 2.68 |
| **schema** | **1.000** | **0.933** | **1.000** | 0.400 | 0.323 | 0.357 | **1.05** |
| schema_example | 1.000 | 0.933 | 0.867 | 0.333 | 0.323 | 0.328 | 1.07 |
| schema_full_names | 1.000 | 0.933 | 1.000 | 0.357 | 0.323 | 0.339 | 1.08 |

**Chosen design: `schema`.** Age and sex are what the downstream rule checks need, and they must be machine-readable every time. `schema` gives 100% valid JSON, sex 15/15 and age 14/15, and it runs 2.5× faster than `minimal`.

## What we learned (error analysis)
1. **The schema fixed the format.** Four of 15 `minimal` replies were cut off mid-JSON: the model wrote nested objects with extra fields (`"onset_age"`, `"treatment"`, …) and ran out of tokens. Most of `minimal`'s low age and sex scores come from those unusable replies.
2. **`minimal` scored best on conditions, for a real reason.** When it worked, it often wrote both forms, e.g. `"copd (chronic obstructive pulmonary disease)"`, which matches the full-name labels. The schema prompts said "use short names", and the model copied abbreviations from the note (`chf`, `bph`, `copd`, `cad`, `htn`, `tb`).
3. **The worked example made sex worse** (1.00 → 0.87). For a "3-day-old female infant" and an "obese woman" it answered `unknown`. A likely cause is the example anchoring the model on one fixed way of describing a patient.
4. **The full-names rule didn't help** (F1 0.357 → 0.339). For 11 of 15 notes the conditions were identical to `schema`; the 1.5B model kept copying abbreviations. Where it did change its answer, it sometimes **invented** diagnoses not in the note (topic 34: "anorexia nervosa", "menopause-related depression"). A model this small copies wording from the note rather than following fine-grained style instructions.
5. **Errors common to every design:**
   - "5 months old" extracted as age 5 instead of 0 (topic 50), despite the rule for babies;
   - a family-history condition taken as the patient's (topic 62: "family history of CAD" → `cad`), while the real finding (carotid stenosis, described later in the note) was missed;
   - an obstetric abbreviation taken as a disease (topic 63: "2 NVDs", normal vaginal deliveries).
6. **Labelling caught errors too.** Comparing model output with our labels exposed one mislabelled note (topic 54 was marked female; the note says "a 57-year-old man"). Two notes (46, 52) were missing conditions that are confirmed later in the text (tuberculosis, cholera). We corrected all three before the final run reported above. `--rescore` re-scores saved replies after a label change without rerunning the model.

## Limitations
- Only 15 notes: one note changes age or sex accuracy by 0.067.
- The condition matcher is lenient (substring), but it can't match abbreviations to full names ("chf" ≠ "congestive heart failure"). We chose **not** to add an abbreviation map to the scorer: building one after seeing these outputs would tune the metric to the test notes.
- One labeller, so there is no inter-annotator agreement.
