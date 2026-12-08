"""Extract structured facts (age, sex, conditions) from a patient description.

Written with AI assistance; see ATTRIBUTION.md.

Example:
    "A 45-year-old man with anaplastic astrocytoma and hypertension ..."
    -> {"age": 45, "sex": "male", "conditions": ["anaplastic astrocytoma", "hypertension"]}

Why: age and sex drive simple, transparent rule checks against a trial's age
range and sex (step 5), and the app can show the user what was understood.

We compare four prompt designs (rubric: prompt engineering with >= 3 designs):
    minimal         - one sentence asking for JSON
    schema          - exact JSON schema plus rules (types, "unknown", no guessing)
    schema_example  - the schema prompt plus one worked example
    schema_full_names - the schema prompt, but asking for full disease names
                        instead of abbreviations. Added after error analysis:
                        the schema prompts wrote "chf", "copd", "bph", which do
                        not match the hand labels or the wording of trial criteria.
"""

from __future__ import annotations

import json
import re

FIELDS = ("age", "sex", "conditions")

# ---------------------------------------------------------------------------
# The three prompt designs
# ---------------------------------------------------------------------------

_SCHEMA_RULES = """Return a JSON object with exactly these keys:
{
  "age": integer age in years, or null if not stated (use 0 for babies under 1 year),
  "sex": "male", "female", or "unknown",
  "conditions": list of diseases or diagnoses explicitly named in the note (current or past)
}
Rules:
- Only include conditions that are named in the note. Do not guess a diagnosis from symptoms.
- Do not include symptoms (e.g. "fever", "chest pain") or test results as conditions.
- Use short names, e.g. "type 2 diabetes", "hypertension".
- Output only the JSON object, nothing else."""

# A made-up note (not from TREC) so the example never leaks test data.
# Same rules, but full names instead of abbreviations (see module docstring).
_SCHEMA_RULES_FULL_NAMES = _SCHEMA_RULES.replace(
    '- Use short names, e.g. "type 2 diabetes", "hypertension".',
    # Example abbreviations deliberately do NOT occur in the hand-labeled notes,
    # so the prompt gives no answers for the notes it is scored on.
    '- Write full disease names and expand abbreviations, e.g. "multiple sclerosis" not "MS",\n'
    '  "systemic lupus erythematosus" not "SLE".',
)
assert _SCHEMA_RULES_FULL_NAMES != _SCHEMA_RULES

_EXAMPLE_NOTE = (
    "A 62-year-old woman with a history of type 2 diabetes and hypertension presents "
    "with two days of fever and productive cough. She was treated for breast cancer "
    "10 years ago. Chest X-ray shows a right lower lobe infiltrate."
)
_EXAMPLE_ANSWER = '{"age": 62, "sex": "female", "conditions": ["type 2 diabetes", "hypertension", "breast cancer"]}'

SYSTEM_PROMPT = "You extract structured information from clinical notes."


def build_messages(patient: str, design: str) -> list[dict]:
    """Build the chat messages for one of the three prompt designs."""
    if design == "minimal":
        user = f"Extract the patient's age, sex and medical conditions from this note as JSON.\n\nNote:\n{patient}"
    elif design == "schema":
        user = f"{_SCHEMA_RULES}\n\nNote:\n{patient}"
    elif design == "schema_full_names":
        user = f"{_SCHEMA_RULES_FULL_NAMES}\n\nNote:\n{patient}"
    elif design == "schema_example":
        user = (f"{_SCHEMA_RULES}\n\nExample note:\n{_EXAMPLE_NOTE}\nExample answer:\n{_EXAMPLE_ANSWER}"
                f"\n\nNote:\n{patient}")
    else:
        raise ValueError(f"unknown design {design!r}")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


PROMPT_DESIGNS = ("minimal", "schema", "schema_example", "schema_full_names")

# ---------------------------------------------------------------------------
# Parsing the model's reply
# ---------------------------------------------------------------------------


def parse_json(reply: str) -> dict | None:
    """Pull the first {...} object out of the reply (models often add ``` fences
    or extra sentences). Return None if no valid JSON object is found."""
    start, end = reply.find("{"), reply.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(reply[start:end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def normalize(raw: dict | None) -> dict:
    """Turn whatever the model returned into {age: int|None, sex: str, conditions: list[str]}."""
    raw = raw or {}
    return {
        "age": normalize_age(raw.get("age")),
        "sex": normalize_sex(raw.get("sex") or raw.get("gender")),
        "conditions": normalize_conditions(raw.get("conditions") or raw.get("medical_conditions")),
    }


def normalize_age(value) -> int | None:
    """Turn the model's age answer into an integer, or None if there is none."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    match = re.search(r"\d+", str(value or ""))
    return int(match.group()) if match else None


def normalize_sex(value) -> str:
    """Map the model's sex answer to 'male', 'female' or 'unknown'."""
    text = str(value or "").strip().lower()
    if text in {"male", "m", "man", "boy"}:
        return "male"
    if text in {"female", "f", "woman", "girl"}:
        return "female"
    return "unknown"


_NAME_KEYS = ("condition", "condition_name", "name", "diagnosis", "disease")


def _condition_name(item) -> str:
    """A condition may come back as a plain string or, from loosely prompted
    models, as an object like {"condition": "copd", "duration": "2 years"}.
    For objects keep only the name; turning the whole object into one string
    would let the lenient matcher hit words in unrelated fields."""
    if isinstance(item, dict):
        for key in _NAME_KEYS:
            if isinstance(item.get(key), str):
                return item[key]
        return ""
    return str(item)


def normalize_conditions(value) -> list[str]:
    """Turn the model's condition answer into a clean, lower-case list
    without blanks or duplicates."""
    if isinstance(value, str):
        value = re.split(r"[;,]", value)
    if not isinstance(value, list):
        return []
    cleaned = [re.sub(r"\s+", " ", _condition_name(v)).strip().lower() for v in value]
    return [c for c in dict.fromkeys(cleaned) if c]   # drop blanks and duplicates


# ---------------------------------------------------------------------------
# Scoring against hand labels
# ---------------------------------------------------------------------------


def conditions_match(a: str, b: str) -> bool:
    """Lenient match: equal, or one name contains the other
    (e.g. "astrocytoma" vs "anaplastic astrocytoma")."""
    a, b = a.lower().strip(), b.lower().strip()
    if a == b:
        return True
    shorter, longer = sorted((a, b), key=len)
    return len(shorter) >= 4 and shorter in longer


def count_condition_matches(predicted: list[str], gold: list[str]) -> int:
    """Number of gold conditions matched, each predicted item used at most once."""
    unused = list(predicted)
    matched = 0
    for g in gold:
        for p in unused:
            if conditions_match(p, g):
                unused.remove(p)
                matched += 1
                break
    return matched


def score_extractions(predictions: list[dict], gold: list[dict]) -> dict:
    """Compare normalized predictions with hand labels (same order).

    Returns age accuracy, sex accuracy, and condition precision/recall/F1
    (micro-averaged: total matches over all notes).
    """
    n = len(gold)
    age_correct = sum(p["age"] == g["age"] for p, g in zip(predictions, gold))
    sex_correct = sum(p["sex"] == g["sex"] for p, g in zip(predictions, gold))
    matches = sum(count_condition_matches(p["conditions"], g["conditions"]) for p, g in zip(predictions, gold))
    n_pred = sum(len(p["conditions"]) for p in predictions)
    n_gold = sum(len(g["conditions"]) for g in gold)
    precision = matches / n_pred if n_pred else 0.0
    recall = matches / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"age_accuracy": age_correct / n, "sex_accuracy": sex_correct / n,
            "conditions_precision": precision, "conditions_recall": recall, "conditions_f1": f1}
