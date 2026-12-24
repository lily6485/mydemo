"""Behavioral scoring and alignment with EEG event markers."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
from pathlib import Path


def _missing_text(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip().lower() in {"", "n/a", "na", "nan", "none"}



def read_behavior_tsv(path: str | Path) -> pd.DataFrame:
    """Read behavior TSV without coercing digit masks and losing leading zeros."""
    return pd.read_csv(
        path,
        sep="\t",
        dtype={"sequence": str, "response": str, "triggerCorrect": str},
    )

def score_from_transcription(sequence: str, response: str) -> int:
    """Count correctly recalled digits in their original serial positions."""
    seq = "".join(ch for ch in str(sequence) if ch.isdigit())
    resp = "".join(ch for ch in str(response) if ch.isdigit())
    return sum(a == b for a, b in zip(seq, resp))


def reconcile_behavior(items: pd.DataFrame, behavior: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Join memory trials by global trial number and audit all score channels.

    In ds003838, ``trial`` in the behavior TSV is the global trial number in the
    EEG event sequence (the first memory trial is trial 4 in the first block).
    """
    required = {"trial", "condition", "sequence", "response", "partialScore", "triggerCorrect"}
    missing = required.difference(behavior.columns)
    if missing:
        raise ValueError(f"behavior TSV missing required columns: {sorted(missing)}")

    beh = behavior.copy()
    beh["trial"] = pd.to_numeric(beh["trial"], errors="raise").astype(int)
    beh["condition"] = pd.to_numeric(beh["condition"], errors="raise").astype(int)
    beh["partialScore"] = pd.to_numeric(beh["partialScore"], errors="raise").astype(int)
    mem = items.loc[items["condition"] == "memory"].copy()
    trial_rows = mem.drop_duplicates("trial_number")[
        ["trial_number", "block", "sequence_length", "correctness_mask"]
    ]
    trial_rows = trial_rows.rename(
        columns={"trial_number": "trial", "sequence_length": "event_length"}
    )
    merged = beh.merge(trial_rows, on="trial", how="outer", indicator=True, validate="one_to_one")

    score_mismatch = 0
    mask_mismatch = 0
    length_mismatch = 0
    response_missing = 0
    transcription_score_mismatch = 0
    for row in merged.to_dict("records"):
        if row.get("_merge") != "both":
            continue
        if int(row["condition"]) != int(row["event_length"]):
            length_mismatch += 1
        mask = str(row["triggerCorrect"])
        event_mask = str(row["correctness_mask"])
        if len(mask) != int(row["condition"]):
            length_mismatch += 1
        if mask != event_mask:
            mask_mismatch += 1
        if sum(ch == "1" for ch in mask) != int(row["partialScore"]):
            score_mismatch += 1
        if _missing_text(row.get("response")):
            response_missing += 1
        else:
            recomputed = score_from_transcription(row["sequence"], row["response"])
            if recomputed != int(row["partialScore"]):
                transcription_score_mismatch += 1

    qc = {
        "behavior_rows": int(len(beh)),
        "event_memory_trials": int(len(trial_rows)),
        "matched_memory_trials": int((merged["_merge"] == "both").sum()),
        "unmatched_behavior_or_event_trials": int((merged["_merge"] != "both").sum()),
        "score_trigger_mismatches": score_mismatch,
        "event_trigger_mask_mismatches": mask_mismatch,
        "sequence_or_mask_length_mismatches": length_mismatch,
        "missing_verbatim_responses": response_missing,
        "transcription_vs_partial_score_mismatches": transcription_score_mismatch,
    }
    return merged, qc


def split_behavioral_outcome(merged: pd.DataFrame, blocks: list[int]) -> float:
    """Equal-weighted mean of per-trial position-correct proportions in selected blocks."""
    data = merged.loc[(merged["_merge"] == "both") & (merged["block"].isin(blocks))].copy()
    if data.empty:
        raise ValueError(f"No behavior rows for blocks {blocks}")
    data["trial_rate"] = data["partialScore"] / data["condition"]
    by_length = data.groupby("condition")["trial_rate"].mean()
    if set(by_length.index.astype(int)) != {5, 9, 13}:
        raise ValueError(f"Split {blocks} is not balanced across 5/9/13 conditions")
    return float(by_length.mean())
