"""TrialMatch pipeline: patient description -> ranked trials with eligibility.

Written with AI assistance; see ATTRIBUTION.md.

This is the full system the demo shows, as one object:

    1. Retrieval (Partner 1, src/retrieval): TF-IDF + MiniLM hybrid search over the
       trial pool, then the fine-tuned cross-encoder reorders the top 100.
    2. Eligibility (Partner 2, src/eligibility): the LoRA fine-tuned Qwen2.5-1.5B
       scores every retrieved trial as eligible / excluded / not relevant.
    3. Re-ranking: trials are ordered by expected TREC gain,
       2 * P(eligible) + P(excluded), the rule evaluated in end_to_end.py.
    4. Patient summary: age, sex and conditions extracted with the `schema`
       prompt (the best design in docs/extraction_prompts.md).
    5. Optional explanation for one trial: step-by-step reasoning from the base
       model (chain-of-thought prompt). Shown as model-generated text only; it is
       not used for the decision because CoT hurt accuracy (iteration 3).

The UI lives in app.py; keeping the logic here lets it be tested without a GPU.
"""

from __future__ import annotations

import time

LABEL_TEXT = {"eligible": "Likely eligible", "excluded": "Likely excluded", "not_relevant": "Probably not relevant"}
MAX_PATIENT_CHARS = 4000   # guard against pasting whole medical records


class TrialMatchPipeline:
    """The app's full pipeline: retrieve trials for a patient, score each one
    with the eligibility model, and re-rank them by expected benefit."""

    def __init__(self, retriever, scorer, extractor_llm=None):
        """retriever: object with .search(text, k) -> list of trial dicts (src.retrieval.TrialRetriever)
        scorer: object with .predict(patient, trial) -> {"probs": {...}} (e.g. LabelScorer with the LoRA model)
        extractor_llm: LocalLLM used for the patient summary and explanations (optional)."""
        self.retriever = retriever
        self.scorer = scorer
        self.extractor_llm = extractor_llm

    def run(self, patient: str, k: int = 10, candidates: int = 20) -> dict:
        """Retrieve `candidates` trials, score them, return the best k after eligibility re-ranking."""
        patient = (patient or "").strip()
        if not patient:
            raise ValueError("Please enter a patient description.")
        patient = patient[:MAX_PATIENT_CHARS]
        timings = {}

        start = time.time()
        retrieved = self.retriever.search(patient, k=candidates)
        timings["retrieval_s"] = time.time() - start

        start = time.time()
        results = []
        for trial in retrieved:
            probs = self.scorer.predict(patient, trial)["probs"]
            label = max(probs, key=probs.get)
            results.append({**trial, "probs": probs, "label": label, "label_text": LABEL_TEXT[label],
                            "confidence": probs[label],
                            "expected_gain": 2 * probs["eligible"] + probs["excluded"],
                            "retrieval_rank": trial.get("rank")})
        timings["eligibility_s"] = time.time() - start

        results.sort(key=lambda r: (-r["expected_gain"], r["retrieval_rank"] or 0))
        for new_rank, r in enumerate(results, start=1):
            r["rank"] = new_rank

        summary = self.summarize_patient(patient) if self.extractor_llm else None
        return {"patient": patient, "summary": summary, "trials": results[:k], "timings": timings}

    def summarize_patient(self, patient: str) -> dict:
        """Extract age, sex and named conditions from the patient text with the
        base model and the `schema` extraction prompt."""
        from src.eligibility.extraction import build_messages, normalize, parse_json
        reply = self.extractor_llm.chat(build_messages(patient, "schema"), max_new_tokens=150)
        return normalize(parse_json(reply))

    def explain(self, patient: str, trial: dict) -> str:
        """Step-by-step reasoning for one trial (model-generated; may be wrong)."""
        if self.extractor_llm is None:
            return "Explanations are not available (no base model loaded)."
        from src.eligibility.few_shot import build_cot_messages
        return self.extractor_llm.chat(build_cot_messages(patient, trial), max_new_tokens=200)
