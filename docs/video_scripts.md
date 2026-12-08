# Video scripts

Speakers: **L** = Lydia (retrieval), **D** = Diya (eligibility and app). Speaking pace is about 130 words per minute; the times assume that. Lines in *italics* say what is on screen. Change any wording so it sounds like you.

---

## 1. Project demo (target 4–4.5 min, no code)

### 0:00–0:35 · The problem (D)
*Slide: "Finding a clinical trial is hard". ClinicalTrials.gov search page; one trial's long criteria list.*

> Clinical trials are how new treatments get tested, but many trials struggle to enroll enough patients, and many patients never hear about a trial they could join. ClinicalTrials.gov lists hundreds of thousands of studies, and each one has a long list of rules about who can take part. Checking those rules by hand, one trial at a time, is slow work for doctors and research coordinators.

### 0:35–1:05 · What TrialMatch does (L)
*Slide: pipeline diagram. Patient description → search 26,000 trials → reorder top 100 → eligibility check of the top 20 → ranked list with labels.*

> TrialMatch automates the first pass. You type a short description of a patient, in plain language. First it searches about twenty-six thousand trials and keeps the hundred that best match. Then a second model reads the patient and each trial together and reorders them. Finally, a language model reads each top trial's eligibility rules and estimates whether this patient could actually join.

### 1:05–2:50 · Live demo (D)
*Screen: the app. Example patient already in the box.*

> Here's a 58-year-old woman with shortness of breath, a dry cough, and a CT scan consistent with idiopathic pulmonary fibrosis. I'll click Find trials.

*Click. Results appear.*

> It takes about three seconds. At the top, the model pulled out a short summary: age 58, female, idiopathic pulmonary fibrosis. Below that is the ranked list. Every trial gets a label: likely eligible, likely excluded, or probably not relevant. Next to the label is how confident the model is. The trials that look most likely to accept her are moved to the top.

*Point at a row where "excluded" sits above "eligible".*

> The order is by expected benefit, so a trial labelled "excluded" can sit above an "eligible" one when the model's chances are close. The note under the table explains that.

*Pick a trial in "Show details". Scroll through criteria.*

> If I open a trial, I see the model's probabilities and the trial's actual eligibility criteria, with a link to the official page.

*Click "Explain this trial".*

> And I can ask for a step-by-step explanation. This is useful, but look at it closely: it says the trial has no specific criteria, yet the trial requires being able to travel to UCSF. That's why the app labels explanations as model-generated and possibly wrong. TrialMatch is meant to narrow down the list for a person, not to make the decision.

### 2:50–3:50 · Does it work? (L, then D)
*Slide: retrieval bar chart, nDCG@10 by system (TF-IDF 0.45, MiniLM 0.47, Hybrid 0.53, + fine-tuned reranker 0.57).*

> **L:** We tested on fifty patients from a standard benchmark, the TREC Clinical Trials Track, which comes with expert judgments. We never trained on these patients. Combining keyword search with a neural search did better than either alone. Fine-tuning the reordering model on last year's judgments made it our best retrieval step.

*Slide: end-to-end table, highlighting eligible P@10 0.39 → 0.48.*

> **D:** Then we asked whether checking eligibility actually helps patients. It does. After our eligibility model re-ranks the results, each patient's top ten contains about one more trial they're truly eligible for. That's on top of the best retrieval system.

### 3:50–4:30 · Limits and takeaway (D)
*Slide: three bullets.*

> It's not perfect. On a balanced test, the eligibility model is right about half the time, compared with a third for guessing. It struggles when a patient's diagnosis is implied but never named, and when the rules involve exact numbers like age limits. Our analysis suggests fixes for both. TrialMatch shows that a small model you can run yourself can already make trial search more patient-centred. Thanks for watching.

---

## 2. Technical walkthrough (target 8.5–9.5 min)

### 0:00–0:50 · Overview and data (D)
*Screen: repo tree in the editor; README Evaluation section.*

> This is TrialMatch: retrieval, then eligibility classification, then re-ranking and a web app. Retrieval lives in `src/retrieval` and the notebooks. Eligibility and the app live in `src/eligibility` and `src/app`. Data is the TREC Clinical Trials Track. Every judgment is a patient–trial pair labelled not relevant, excluded, or eligible. We trained and tuned only on 2021 and used 2022's fifty patients once, as the test set. For every training split we held out whole patients, never individual pairs, so the model never sees a test patient's other trials.

### 0:50–3:50 · Retrieval (L)
*Screen: notebooks 01–03, then `docs/hybrid_weight_2021.png`.*

> I started with a TF-IDF baseline and tuned stop words and sublinear term frequency: 0.445 nDCG@10. Then I tried three dense embedding models. The surprise was that the general-purpose MiniLM beat both medical models. PubMedBERT with mean pooling was not trained for sentence similarity, and MedCPT was trained on short queries against article abstracts, not long patient notes. Next I combined TF-IDF and MiniLM. Each model's top thousand scores are min-max normalized, then mixed with a weight I chose on 2021. This hybrid reached 0.528, better than either alone.

*Screen: notebook 04, training loop.*

> For reranking I used a cross-encoder, which reads the patient and trial together. Off the shelf, a model trained on web search made results worse, 0.442. So I fine-tuned it on 2021 with binary cross-entropy: eligible is 1, excluded is a half, not relevant is 0. I chose the epoch on fifteen validation patients. That gave 0.569 on 2022, our best retrieval number.

*Screen: `docs/rerank_per_topic.png`, then `src/retrieval/retrieve.py`.*

> Per patient, the reranker helped 28 and hurt 21. The worst cases describe symptoms without naming the diagnosis, so the right trials never reach the candidate list. Note length didn't matter. Finally I packaged the whole pipeline as `TrialRetriever` in `retrieve.py`, which the app calls.

### 3:50–4:50 · Eligibility: first attempts (D)
*Screen: `src/eligibility/zero_shot.py`, then `llm.py` `score_options`.*

> My half takes one patient and one trial and predicts the label. The test set is 150 balanced 2022 pairs, so guessing the majority class gives 33 percent accuracy. I started zero-shot with Qwen2.5-1.5B-Instruct: a prompt with the TREC label definitions, and the model writes an answer. Macro-F1 was only 0.21, because the model nearly always said the same label. Instead of parsing generated text, I score each label directly: `score_options` computes the log-probability of each label string after the prompt. To keep memory small, it applies the vocabulary layer only at the label positions. That bug crashed my laptop at first. The model still preferred one label, so I added calibration from Zhao et al.: estimate the model's label prior on 2021 pairs and divide it out. That raised macro-F1 to 0.42.

### 4:50–5:30 · Few-shot and chain of thought (D)
*Screen: `few_shot.py`; `docs/eligibility_iterations.md` table.*

> Few-shot prompting, one solved 2021 example per label, raised macro-F1 to 0.47. Chain-of-thought, where the model reasons first and then picks a label, made it worse, 0.34, and was eight times slower. The small model's reasoning often drifted away from the criteria. So I didn't use it for decisions; in the app it's only an optional explanation.

### 5:30–6:50 · LoRA fine-tuning (D)
*Screen: `lora.py` `encode_example`, then the `train` loop, then `docs/figures/lora_training_curves.png`.*

> The biggest gain came from fine-tuning with LoRA. `encode_example` builds the same prompt, appends the gold label, and sets every prompt token's target to minus 100, so the loss covers only the label tokens. LoRA adds rank-16 adapters to the attention projections, about 4 million parameters, under half a percent of the model. I wrote the training loop myself: AdamW, warm-up then cosine decay, gradient accumulation, gradient clipping, and fp16 mixed precision with a gradient scaler, because the course GPU had no bfloat16. I trained on 60 patients from 2021 and validated on 15 others. My GPU session ran out at step 75 of 150, so the script saves history at every evaluation and keeps the best adapter. Validation loss was lowest at step 45. On the 2022 test set the result is 0.520 accuracy and 0.484 macro-F1, the best of every method, and it takes only 0.16 seconds per pair.

### 6:50–7:35 · Error analysis (D)
*Screen: `docs/figures/confusion_matrices.png`, then `docs/error_analysis.md`.*

> The confusion matrices show where errors moved. The prompted models over-predict "excluded". The LoRA model learned to spot off-topic trials, 47 of 50, but sends 29 truly excluded pairs to "not relevant". Reading those cases, several are trials for a different population, like healthy volunteers: the assessors call that "excluded", while our prompt's definition says "not relevant". Other errors come from diagnoses that are implied but never named, and from age limits the model ignores. That's a case for checking age with a rule, using the age we extract.

### 7:35–8:05 · Patient extraction (D)
*Screen: `docs/extraction_prompts.md` table.*

> For the patient summary I compared four prompt designs for extracting age, sex and conditions as JSON. I checked them against 15 notes I labelled by hand. Giving the model a schema took valid JSON from 73 to 100 percent and age accuracy from 40 to 93 percent, so the app uses that design.

### 8:05–8:50 · End to end and the app (D)
*Screen: `end_to_end.py` `rerank_by_eligibility`, `docs/end_to_end.md` table; then `src/app/pipeline.py`.*

> To combine both halves, I re-rank each patient's top 20 retrieved trials by expected TREC gain, two times P(eligible) plus P(excluded). In a 2-by-2 ablation, eligibility re-ranking raises nDCG@10 from 0.528 to 0.585 and eligible precision at 10 from 0.39 to 0.48. With the cross-encoder, the gains overlap. A perfect classifier would reach 0.79, so ours closes about a fifth of the gap. `pipeline.py` puts it all together: retrieve, score, re-rank, summarize. `app.py` is the Gradio interface, and the tests use fake models so they run without a GPU.

### 8:50–9:20 · Challenges and wrap-up (D, L)
> **D:** The hardest parts were practical. One was memory: the full vocabulary output crashed my laptop. Another was GPUs: a P100 needed a different PyTorch build, and sessions ran out mid-training. Along the way I learned that small models need their output constrained and calibrated before prompt tricks help.
>
> **L:** For retrieval, the lesson was to tune on your own task: the general model beat the medical ones, and the reranker only helped after fine-tuning. Everything is documented in the README and docs folder. Thanks!

---

### Slides and figures to prepare
- **Pipeline diagram:** patient → hybrid search → cross-encoder → LoRA eligibility → ranked list.
- **Retrieval bar chart:** nDCG@10 by system, from `docs/results_2022.csv`.
- **End-to-end table:** from `docs/end_to_end.md`.
- **Figures already in the repo:**
  - `docs/hybrid_weight_2021.png`
  - `docs/rerank_per_topic.png`
  - `docs/figures/lora_training_curves.png`
  - `docs/figures/confusion_matrices.png`
- **Screen recording of the app:** use the restarted app, with the fixed table.

### Recording tips
- Open the app and load one search *before* recording; the first search warms up the GPU.
- Record each section separately and join them; re-recording one section is much easier than redoing everything.
- Videos go in the repo (e.g. `videos/`). If a file is over 100 MB, GitHub won't take it: compress it, or use Git LFS.
