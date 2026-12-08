"""Data loading for the eligibility-assessment half of TrialMatch.

Written with AI assistance; see ATTRIBUTION.md.

What this module gives you
--------------------------
- load_topics(year)        -> {topic_id: patient description}
- load_qrels(year)         -> DataFrame of expert labels (topic_id, nct_id, label)
- sample_pairs(qrels, ...) -> a fixed, class-balanced sample of (patient, trial) pairs
- load_trials(nct_ids)     -> {nct_id: trial dict with title, conditions, eligibility text, ...}

Labels follow the TREC Clinical Trials Track convention:
    0 = not relevant, 1 = excluded, 2 = eligible
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

LABEL_NAMES = {0: "not_relevant", 1: "excluded", 2: "eligible"}
LABEL_IDS = {name: idx for idx, name in LABEL_NAMES.items()}

# ir_datasets ids for the two TREC CT years. Both use the 2021 trial snapshot.
IR_DATASETS_IDS = {
    2021: "clinicaltrials/2021/trec-ct-2021",
    2022: "clinicaltrials/2021/trec-ct-2022",
}

# ir_datasets (v0.6.3) ships 2022 topics but not 2022 qrels, so we download
# the official NIST file ourselves.
QRELS_2022_URL = "https://trec.nist.gov/data/trials/qrels2022.txt"

CTGOV_API_URL = "https://clinicaltrials.gov/api/v2/studies/{nct_id}"


# ---------------------------------------------------------------------------
# Patients (topics) and labels (qrels)
# ---------------------------------------------------------------------------

def load_topics(year: int) -> dict[str, str]:
    """Return {topic_id: patient description} for TREC CT 2021 or 2022."""
    import ir_datasets  # imported here so the rest of the module works without it

    dataset = ir_datasets.load(IR_DATASETS_IDS[year])
    return {q.query_id: q.text.strip() for q in dataset.queries_iter()}


def load_qrels(year: int) -> pd.DataFrame:
    """Return expert relevance labels as a DataFrame.

    Columns: topic_id (str), nct_id (str), label (int 0/1/2), label_name (str)
    """
    if year == 2021:
        import ir_datasets

        dataset = ir_datasets.load(IR_DATASETS_IDS[2021])
        rows = [(q.query_id, q.doc_id, q.relevance) for q in dataset.qrels_iter()]
    elif year == 2022:
        rows = _read_trec_qrels_file(_download_once(QRELS_2022_URL, DATA_DIR / "raw" / "qrels2022.txt"))
    else:
        raise ValueError(f"year must be 2021 or 2022, got {year}")

    df = pd.DataFrame(rows, columns=["topic_id", "nct_id", "label"])
    df["label"] = df["label"].astype(int)
    df["label_name"] = df["label"].map(LABEL_NAMES)
    return df


def _read_trec_qrels_file(path: Path) -> list[tuple[str, str, int]]:
    """Parse a standard TREC qrels file: 'topic iteration doc_id relevance'."""
    rows = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 4:
                topic_id, _iteration, nct_id, relevance = parts
                rows.append((topic_id, nct_id, int(relevance)))
    return rows


def _download_once(url: str, dest: Path) -> Path:
    """Download url to dest unless it is already there (simple file cache)."""
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        dest.write_bytes(response.content)
    return dest


def sample_pairs(qrels: pd.DataFrame, n_per_label: int, seed: int = 0,
                 labels: tuple[int, ...] = (0, 1, 2)) -> pd.DataFrame:
    """Draw a class-balanced, reproducible sample of (topic, trial) pairs.

    The raw qrels are dominated by label 0 (~70-80%), so a random sample would
    make "always predict not relevant" look great. Balancing makes accuracy and
    macro-F1 meaningful. The same seed always gives the same pairs, so every
    prompting / fine-tuning variant is scored on identical data.
    """
    parts = []
    for label in labels:
        subset = qrels[qrels["label"] == label]
        parts.append(subset.sample(n=min(n_per_label, len(subset)), random_state=seed))
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def load_eval_set(year: int, n_per_label: int, seed: int = 0, source: str = "api"):
    """One call for everything an experiment needs.

    Returns (topics, pairs, trials): patient texts, a balanced sample of labeled
    pairs, and the trials those pairs refer to. Pairs whose trial could not be
    loaded are dropped so every remaining pair is complete.
    """
    topics = load_topics(year)
    pairs = sample_pairs(load_qrels(year), n_per_label, seed=seed)
    trials = load_trials(pairs["nct_id"], source=source)
    pairs = pairs[pairs["nct_id"].isin(trials)].reset_index(drop=True)
    return topics, pairs, trials


# ---------------------------------------------------------------------------
# Trials
# ---------------------------------------------------------------------------

def load_trials(nct_ids, source: str = "api", cache_path: Path | None = None) -> dict[str, dict]:
    """Return {nct_id: trial} for the requested trials.

    Each trial is a dict with keys:
        nct_id, title, conditions, summary, eligibility, min_age, max_age, sex

    source="ir_datasets": the exact 2021 snapshot TREC was judged on. Correct for
        final numbers, but the first call downloads the full corpus (several GB),
        so run it on the Duke OnDemand GPU machine, not a small laptop.
    source="api": fetch only the trials you need from the ClinicalTrials.gov API
        and cache them in data/. Fast and small, but returns the *current*
        version of each trial, which may differ slightly from 2021. Use for
        development only.
    """
    nct_ids = list(dict.fromkeys(nct_ids))  # de-duplicate, keep order
    if source == "ir_datasets":
        return _load_trials_ir_datasets(nct_ids)
    if source == "api":
        return _load_trials_api(nct_ids, cache_path or DATA_DIR / "trials_api_cache.jsonl")
    raise ValueError(f"unknown source {source!r}")


def _load_trials_ir_datasets(nct_ids: list[str]) -> dict[str, dict]:
    """Load trial records from the ir_datasets copy of the TREC corpus."""
    import ir_datasets

    store = ir_datasets.load(IR_DATASETS_IDS[2021]).docs_store()
    trials = {}
    for nct_id, doc in store.get_many(nct_ids).items():
        trials[nct_id] = {
            "nct_id": nct_id,
            "title": doc.title,
            "conditions": doc.condition,
            "summary": doc.summary,
            "eligibility": doc.eligibility,
            # The ir_datasets record has no separate age/sex fields; those
            # appear inside the eligibility text (if at all).
            "min_age": None,
            "max_age": None,
            "sex": None,
        }
    return trials


def _load_trials_api(nct_ids: list[str], cache_path: Path) -> dict[str, dict]:
    """Load trial records from ClinicalTrials.gov, using and extending a
    local JSONL cache so each trial is downloaded only once."""
    cache = _read_jsonl_cache(cache_path)
    missing = [i for i in nct_ids if i not in cache]
    if missing:
        print(f"Fetching {len(missing)} trials from ClinicalTrials.gov (cached in {cache_path.name})...")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "a") as f:
            for nct_id in missing:
                trial = _fetch_trial_from_api(nct_id)
                if trial is not None:
                    cache[nct_id] = trial
                    f.write(json.dumps(trial) + "\n")
                time.sleep(0.1)  # be polite to the public API
    return {i: cache[i] for i in nct_ids if i in cache}


def _fetch_trial_from_api(nct_id: str) -> dict | None:
    """Download one trial from the ClinicalTrials.gov API; None if it fails."""
    response = requests.get(CTGOV_API_URL.format(nct_id=nct_id), timeout=30)
    if response.status_code != 200:
        print(f"  warning: {nct_id} returned HTTP {response.status_code}, skipping")
        return None
    section = response.json().get("protocolSection", {})
    elig = section.get("eligibilityModule", {})
    return {
        "nct_id": nct_id,
        "title": section.get("identificationModule", {}).get("briefTitle", ""),
        "conditions": "; ".join(section.get("conditionsModule", {}).get("conditions", [])),
        "summary": section.get("descriptionModule", {}).get("briefSummary", ""),
        "eligibility": elig.get("eligibilityCriteria", ""),
        "min_age": elig.get("minimumAge"),
        "max_age": elig.get("maximumAge"),
        "sex": elig.get("sex"),
    }


def _read_jsonl_cache(path: Path) -> dict[str, dict]:
    """Read cached trials (one JSON object per line) keyed by NCT id."""
    if not path.exists():
        return {}
    with open(path) as f:
        return {row["nct_id"]: row for row in map(json.loads, f) if row}
