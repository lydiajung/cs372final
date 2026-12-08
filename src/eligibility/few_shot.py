"""In-context learning for eligibility: few-shot examples and chain-of-thought.

Written with AI assistance; see ATTRIBUTION.md.

Both methods keep the model, the scoring and the calibration identical to
zero-shot label scoring; only the prompt changes. That makes the comparison
zero-shot vs few-shot vs chain-of-thought a controlled experiment.

Few-shot: before the real question, the chat contains three solved examples
(one per label) taken from TREC 2021, so the model sees what each label looks
like in practice. 2022 test pairs are never used as examples.

Chain-of-thought (CoT): the model first writes short step-by-step reasoning
(what is the patient's condition, does the trial study it, which criteria
fail), and only then do we score the three labels. The reasoning doubles as an
explanation we can show in the app.
"""

from __future__ import annotations

import pandas as pd

from .data import LABEL_NAMES, load_qrels, load_topics, load_trials
from .zero_shot import LABEL_OPTIONS, SYSTEM_PROMPT, USER_TEMPLATE, build_user_prompt, softmax

# Examples get shorter criteria than the real question so three of them fit
# comfortably in the prompt.
EXAMPLE_CRITERIA_CHARS = 1200


# ---------------------------------------------------------------------------
# Few-shot
# ---------------------------------------------------------------------------

def select_examples(seed: int = 0, source: str = "api", max_patient_chars: int = 700,
                    max_criteria_chars: int = 1500) -> list[dict]:
    """Pick one TREC 2021 pair per label (eligible, excluded, not_relevant).

    Short patient notes and short criteria are preferred so the prompt stays
    small. Each example has a different patient. Returns a list of
    {"topic_id", "nct_id", "patient", "trial", "label"} dicts.
    """
    topics = load_topics(2021)
    qrels = load_qrels(2021)
    qrels = qrels[qrels["topic_id"].map(lambda t: len(topics[t]) <= max_patient_chars)]
    shuffled = qrels.sample(frac=1, random_state=seed)

    examples, used_topics = [], set()
    for label in ("eligible", "excluded", "not_relevant"):
        candidates = shuffled[(shuffled["label_name"] == label) & ~shuffled["topic_id"].isin(used_topics)]
        # Look through candidates in order until one has short enough criteria.
        for start in range(0, len(candidates), 20):
            batch = candidates.iloc[start:start + 20]
            trials = load_trials(batch["nct_id"], source=source)
            fits = [row for _, row in batch.iterrows()
                    if row.nct_id in trials and 0 < len(trials[row.nct_id]["eligibility"]) <= max_criteria_chars]
            if fits:
                row = fits[0]
                examples.append({"topic_id": row.topic_id, "nct_id": row.nct_id,
                                 "patient": topics[row.topic_id], "trial": trials[row.nct_id], "label": label})
                used_topics.add(row.topic_id)
                break
    if len(examples) != 3:
        raise RuntimeError("could not find one short example per label")
    return examples


def build_few_shot_messages(patient: str, trial: dict, examples: list[dict]) -> list[dict]:
    """System prompt, then each example as a user question + assistant answer,
    then the real question."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in examples:
        messages.append({"role": "user",
                         "content": build_user_prompt(ex["patient"], ex["trial"], EXAMPLE_CRITERIA_CHARS)})
        messages.append({"role": "assistant", "content": ex["label"]})
    messages.append({"role": "user", "content": build_user_prompt(patient, trial)})
    return messages


def example_pairs(examples: list[dict]) -> pd.DataFrame:
    """The (topic_id, nct_id) pairs used as examples, so they can be removed
    from the 2021 calibration set."""
    return pd.DataFrame([{"topic_id": e["topic_id"], "nct_id": e["nct_id"]} for e in examples])


# ---------------------------------------------------------------------------
# Chain-of-thought
# ---------------------------------------------------------------------------

# Same information and label definitions as the zero-shot prompt, but the last
# line asks for reasoning first.
COT_TEMPLATE = USER_TEMPLATE.replace(
    "Answer with only the label: eligible, excluded, or not_relevant.",
    "Think step by step, in at most 5 short sentences:\n"
    "1. What is the patient's main condition?\n"
    "2. Does this trial study that condition?\n"
    "3. If so, does the patient fail any inclusion criterion or meet any exclusion criterion?\n"
    "Do not give the final label yet.",
)
assert COT_TEMPLATE != USER_TEMPLATE

FINAL_ANSWER_PROMPT = ("Based on your reasoning, give the final label. "
                       "Answer with only the label: eligible, excluded, or not_relevant.")


def build_cot_messages(patient: str, trial: dict) -> list[dict]:
    """Chat messages asking the model to reason step by step about the pair
    before giving a label."""
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(patient, trial, template=COT_TEMPLATE)}]


class CoTScorer:
    """Two steps: (1) generate reasoning, (2) score the three labels as the
    answer to a follow-up question, with the reasoning in the conversation."""

    def __init__(self, llm, max_reasoning_tokens: int = 160):
        """llm: a LocalLLM; max_reasoning_tokens caps the reasoning length."""
        self.llm = llm
        self.max_reasoning_tokens = max_reasoning_tokens

    def predict(self, patient: str, trial: dict) -> dict:
        """Return {"probs": {label: probability}, "reasoning": str}."""
        messages = build_cot_messages(patient, trial)
        reasoning = self.llm.chat(messages, max_new_tokens=self.max_reasoning_tokens)
        messages = messages + [{"role": "assistant", "content": reasoning},
                               {"role": "user", "content": FINAL_ANSWER_PROMPT}]
        log_probs = self.llm.score_options(messages, LABEL_OPTIONS)
        return {"probs": softmax(log_probs), "reasoning": reasoning}


assert set(LABEL_OPTIONS) == set(LABEL_NAMES.values())
