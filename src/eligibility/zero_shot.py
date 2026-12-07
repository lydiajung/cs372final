"""Zero-shot trial-level eligibility classification.

AI attribution: this file was generated with the help of Claude Code (Claude Opus 5.5)
and then reviewed and tested by the eligibility owner. See ATTRIBUTION.md.

"Zero-shot" means the model gets instructions but no worked examples. Given a
patient note and one trial, it answers with one of the TREC labels:
    eligible / excluded / not_relevant

This is the simplest LLM method and the reference point for few-shot,
chain-of-thought and LoRA fine-tuning later on.
"""

from __future__ import annotations

import math
import re

from .data import LABEL_IDS

# Long criteria lists are cut so prompts stay fast on small models.
# The median trial is ~800 characters, so this rarely truncates.
MAX_CRITERIA_CHARS = 3000

SYSTEM_PROMPT = (
    "You are a clinical research coordinator who screens patients for clinical trials. "
    "You read a patient description and a trial's eligibility criteria and decide "
    "whether the patient could enroll."
)

# The label definitions mirror the TREC Clinical Trials Track assessor guidelines.
USER_TEMPLATE = """Patient description:
{patient}

Clinical trial: {title}
Conditions studied: {conditions}

Eligibility criteria:
{criteria}

Choose exactly one label:
- eligible: the patient has the condition the trial studies and meets its criteria.
- excluded: the patient has the condition the trial studies but fails an inclusion criterion or meets an exclusion criterion.
- not_relevant: the trial is not about the patient's condition, or there is not enough information to judge.

Answer with only the label: eligible, excluded, or not_relevant."""


def build_messages(patient: str, trial: dict) -> list[dict]:
    """Fill the prompt template for one (patient, trial) pair."""
    criteria = (trial.get("eligibility") or "").strip()
    if len(criteria) > MAX_CRITERIA_CHARS:
        criteria = criteria[:MAX_CRITERIA_CHARS] + "\n[criteria truncated]"
    user = USER_TEMPLATE.format(
        patient=patient.strip(),
        title=trial.get("title", ""),
        conditions=trial.get("conditions", "") or "not listed",
        criteria=criteria or "not listed",
    )
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]


# Patterns checked by position in the reply: the earliest match wins.
# "not eligible" / "ineligible" are treated as "excluded".
_LABEL_PATTERNS = {
    "not_relevant": r"not[_\s-]?relevant|irrelevant",
    "excluded": r"exclud\w*|not\s+eligible|ineligible",
    "eligible": r"eligible",
}


def parse_label(reply: str) -> str | None:
    """Extract a label from the model's reply; return None if none is found."""
    text = reply.lower()
    best_label, best_pos = None, len(text) + 1
    for label, pattern in _LABEL_PATTERNS.items():
        match = re.search(pattern, text)
        if match and match.start() < best_pos:
            best_label, best_pos = label, match.start()
    return best_label


class ZeroShotClassifier:
    """Classify (patient, trial) pairs with a LocalLLM and the zero-shot prompt."""

    # If the reply has no recognizable label, fall back to the most cautious one.
    FALLBACK_LABEL = "not_relevant"

    def __init__(self, llm, max_new_tokens: int = 8):
        self.llm = llm
        self.max_new_tokens = max_new_tokens

    def predict(self, patient: str, trial: dict) -> dict:
        """Return {"label": str, "label_id": int, "raw": reply, "parsed": bool}."""
        reply = self.llm.chat(build_messages(patient, trial), max_new_tokens=self.max_new_tokens)
        label = parse_label(reply)
        parsed = label is not None
        label = label or self.FALLBACK_LABEL
        return {"label": label, "label_id": LABEL_IDS[label], "raw": reply, "parsed": parsed}


# The three answers the scorer compares, written exactly as the prompt asks for them.
LABEL_OPTIONS = ["eligible", "excluded", "not_relevant"]


class ZeroShotScorer:
    """Same zero-shot prompt, but instead of generating text we read the model's
    probability for each of the three labels.

    Advantages over generation: the answer is always a valid label (nothing to
    parse), and we get confidence scores we can calibrate (see calibration.py).
    """

    def __init__(self, llm):
        self.llm = llm

    def predict_proba(self, patient: str, trial: dict) -> dict[str, float]:
        """Return {label: probability}, normalized so the three sum to 1."""
        log_probs = self.llm.score_options(build_messages(patient, trial), LABEL_OPTIONS)
        # Softmax over the three log-probabilities (subtract the max for numerical stability).
        top = max(log_probs.values())
        weights = {label: math.exp(lp - top) for label, lp in log_probs.items()}
        total = sum(weights.values())
        return {label: w / total for label, w in weights.items()}

