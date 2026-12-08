"""Zero-shot trial-level eligibility classification.

Written with AI assistance; see ATTRIBUTION.md.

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
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(patient, trial)}]


def build_user_prompt(patient: str, trial: dict, max_criteria_chars: int = MAX_CRITERIA_CHARS,
                      template: str = USER_TEMPLATE) -> str:
    """The user turn for one pair. Few-shot examples pass a smaller
    max_criteria_chars to keep the prompt short; chain-of-thought passes its
    own template."""
    criteria = (trial.get("eligibility") or "").strip()
    if len(criteria) > max_criteria_chars:
        criteria = criteria[:max_criteria_chars] + "\n[criteria truncated]"
    return template.format(
        patient=patient.strip(),
        title=trial.get("title", ""),
        conditions=trial.get("conditions", "") or "not listed",
        criteria=criteria or "not listed",
    )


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
        """llm: a LocalLLM; max_new_tokens caps the length of the reply to parse."""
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


class LabelScorer:
    """Read the model's probability for each of the three labels.

    Instead of generating text, we score each label as the model's reply
    (see LocalLLM.score_options). The answer is always a valid label, and we
    get probabilities we can calibrate (see calibration.py).

    build_messages_fn decides the prompt, so the same scorer serves zero-shot
    (the default) and few-shot prompting (few_shot.py).
    """

    def __init__(self, llm, build_messages_fn=build_messages):
        """llm: a LocalLLM; build_messages_fn builds the prompt (zero-shot by default)."""
        self.llm = llm
        self.build_messages_fn = build_messages_fn

    def predict(self, patient: str, trial: dict) -> dict:
        """Return {"probs": {label: probability}, "reasoning": None}."""
        log_probs = self.llm.score_options(self.build_messages_fn(patient, trial), LABEL_OPTIONS)
        return {"probs": softmax(log_probs), "reasoning": None}


def softmax(log_probs: dict[str, float]) -> dict[str, float]:
    """Turn log-probabilities into probabilities that sum to 1 over the labels
    (subtracting the max first avoids overflow)."""
    top = max(log_probs.values())
    weights = {label: math.exp(lp - top) for label, lp in log_probs.items()}
    total = sum(weights.values())
    return {label: w / total for label, w in weights.items()}
