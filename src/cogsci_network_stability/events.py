"""Reconstruct trial-level records from BIDS item-level events."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

TRIAL_LABEL = re.compile(r"^(control|memory)\s+(\d{1,2})/(\d{1,2})")


def parse_item_label(label: str) -> dict[str, Any] | None:
    """Parse one BIDS ``trial_type`` label.

    Examples from ds003838:
    ``control 02/09: listen to digit 2 ...``
    ``memory 02/09 correct: memorize digit 2 ...``
    ``memory 04/09 error: memorize digit 4 ...``
    """
    match = TRIAL_LABEL.match(str(label).strip())
    if not match:
        return None

    condition, position, sequence_length = match.groups()
    suffix = str(label).strip()[match.end() :].lower()
    correctness: int | None = None
    if condition == "memory":
        if re.search(r"\berror\b", suffix):
            correctness = 0
        elif re.search(r"\bcorrect\b", suffix):
            correctness = 1
        else:
            raise ValueError(f"Memory event lacks correct/error flag: {label!r}")

    position_i, length_i = int(position), int(sequence_length)
    if length_i not in (5, 9, 13):
        raise ValueError(f"Unexpected sequence length {length_i} in {label!r}")
    if not 1 <= position_i <= length_i:
        raise ValueError(f"Invalid item position in {label!r}")

    return {
        "condition": condition,
        "position": position_i,
        "sequence_length": length_i,
        "correct": correctness,
    }



def normalize_event_value(value: Any) -> str | None:
    """Normalize a BIDS trigger value without losing its original digit string."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, int) or (
        isinstance(value, float) and float(value).is_integer()
    ):
        return str(int(value))
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        return text[:-2]
    return text or None


def encode_event_value(fields: dict[str, Any]) -> str:
    """Encode the ds003838 trigger value for one parsed item event."""
    condition = str(fields["condition"])
    prefix = "5" if condition == "control" else "6"
    code = f"{prefix}{int(fields['position']):03d}{int(fields['sequence_length']):02d}"
    if condition == "memory":
        correct = fields.get("correct")
        if correct not in (0, 1):
            raise ValueError("Memory event trigger requires a 0/1 correctness flag")
        code += str(int(correct))
    return code


def parse_event_value(value: Any) -> dict[str, Any] | None:
    """Decode the numeric ds003838 value trigger into item metadata."""
    code = normalize_event_value(value)
    if code is None or not code.isdigit():
        return None
    if len(code) == 6 and code.startswith("5"):
        condition, correct = "control", None
        position, sequence_length = int(code[1:4]), int(code[4:6])
    elif len(code) == 7 and code.startswith("6") and code[-1] in "01":
        condition, correct = "memory", int(code[-1])
        position, sequence_length = int(code[1:4]), int(code[4:6])
    else:
        return None
    if sequence_length not in (5, 9, 13) or not 1 <= position <= sequence_length:
        return None
    return {
        "condition": condition,
        "position": position,
        "sequence_length": sequence_length,
        "correct": correct,
        "event_value": code,
    }


def validate_event_codebook(
    events: pd.DataFrame, sidecar: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Validate raw event labels/codes against each other and the BIDS sidecar."""
    if "trial_type" not in events or "value" not in events:
        raise ValueError("Event table must contain trial_type and value for trigger-code audit")
    levels = {}
    if sidecar is not None:
        levels = sidecar.get("value", {}).get("Levels", {}) or {}
    observed: dict[tuple[str, str], int] = {}
    mapping: list[dict[str, Any]] = []
    for label, raw_value in events[["trial_type", "value"]].itertuples(index=False, name=None):
        label = str(label)
        code = normalize_event_value(raw_value)
        key = (label, code or "")
        observed[key] = observed.get(key, 0) + 1
    for (label, code), count in sorted(observed.items()):
        parsed_label = parse_item_label(label)
        parsed_code = parse_event_value(code)
        expected = encode_event_value(parsed_label) if parsed_label is not None else None
        sidecar_label = levels.get(f"x{code}") if code and code.isdigit() else None
        is_item = parsed_label is not None
        consistent = (not is_item) or (
            parsed_code is not None
            and all(parsed_code.get(k) == parsed_label.get(k)
                    for k in ("condition", "position", "sequence_length", "correct"))
            and code == expected
        )
        if is_item and not consistent:
            raise ValueError(
                f"Trigger code/label mismatch: trial_type={label!r}, value={code!r}, "
                f"expected={expected!r}, decoded={parsed_code!r}"
            )
        if is_item and levels and sidecar_label != label:
            raise ValueError(
                f"BIDS event sidecar mismatch for value x{code}: "
                f"events.tsv={label!r}, sidecar={sidecar_label!r}"
            )
        mapping.append({
            "trial_type": label,
            "value": code,
            "n_observed": count,
            "is_task_item": is_item,
            "parsed_label": parsed_label,
            "decoded_value": parsed_code,
            "expected_value": expected,
            "sidecar_label": sidecar_label,
            "consistent": bool(consistent),
        })
    return mapping


def item_metadata(events: pd.DataFrame, participant_id: str = "") -> pd.DataFrame:
    """Return task-item events with trial number, block, and parsed label fields.

    Each trial is identified by its position-1 event. The ds003838 task has 18
    trial sequences per block: 3 passive, 12 memory, then 3 passive.
    """
    required = {"onset", "sample", "trial_type"}
    missing = required.difference(events.columns)
    if missing:
        raise ValueError(f"events.tsv missing required columns: {sorted(missing)}")

    frame = events.copy().reset_index(drop=True)
    frame["source_event_row_index"] = range(len(frame))
    frame["onset"] = pd.to_numeric(frame["onset"], errors="coerce")
    frame["sample"] = pd.to_numeric(frame["sample"], errors="coerce")
    parsed: list[dict[str, Any]] = []
    for row in frame.to_dict("records"):
        fields = parse_item_label(row.get("trial_type", ""))
        if fields is None:
            continue
        if "value" in row:
            decoded = parse_event_value(row.get("value"))
            if decoded is None or any(
                decoded.get(key) != fields.get(key)
                for key in ("condition", "position", "sequence_length", "correct")
            ):
                raise ValueError(
                    f"{participant_id}: event value/label mismatch for "
                    f"{row.get('trial_type')!r} (value={row.get('value')!r})"
                )
        parsed.append({**row, **fields})

    if not parsed:
        raise ValueError("No control/memory item events found in events.tsv")

    parsed.sort(key=lambda x: (float(x["onset"]), int(x["sample"])))
    trial_number = 0
    current: dict[str, Any] | None = None
    output: list[dict[str, Any]] = []

    def close_trial() -> None:
        nonlocal current
        if current is None:
            return
        expected = list(range(1, current["sequence_length"] + 1))
        observed = [int(x["position"]) for x in current["items"]]
        if observed != expected:
            raise ValueError(
                f"Incomplete or misordered trial {current['trial_number']} for {participant_id}: "
                f"expected positions {expected}, observed {observed}"
            )
        mask = "".join("1" if x["correct"] == 1 else "0" for x in current["items"] if x["correct"] is not None)
        for item in current["items"]:
            output.append(
                {
                    "participant_id": participant_id,
                    "trial_number": current["trial_number"],
                    "block": (current["trial_number"] - 1) // 18 + 1,
                    "block_trial": (current["trial_number"] - 1) % 18 + 1,
                    "condition": current["condition"],
                    "sequence_length": current["sequence_length"],
                    "correctness_mask": mask if current["condition"] == "memory" else None,
                    **item,
                }
            )
        current = None

    for row in parsed:
        if row["position"] == 1:
            close_trial()
            trial_number += 1
            current = {
                "trial_number": trial_number,
                "condition": row["condition"],
                "sequence_length": row["sequence_length"],
                "items": [],
            }
        if current is None:
            raise ValueError("An item event appeared before the first position-1 event")
        if row["condition"] != current["condition"] or row["sequence_length"] != current["sequence_length"]:
            raise ValueError(f"Condition/length changed inside trial {trial_number}")
        expected_position = len(current["items"]) + 1
        if row["position"] != expected_position:
            raise ValueError(
                f"Unexpected position {row['position']} in trial {trial_number}; "
                f"expected {expected_position}"
            )
        current["items"].append(row)

    close_trial()
    result = pd.DataFrame(output)
    return result


def trial_table(items: pd.DataFrame) -> pd.DataFrame:
    """Collapse item events into one row per trial sequence."""
    if items.empty:
        return pd.DataFrame()
    records = []
    for (participant_id, trial_number), group in items.groupby(
        ["participant_id", "trial_number"], sort=True, dropna=False
    ):
        first = group.iloc[0]
        records.append(
            {
                "participant_id": participant_id,
                "trial_number": int(trial_number),
                "block": int(first["block"]),
                "block_trial": int(first["block_trial"]),
                "condition": first["condition"],
                "sequence_length": int(first["sequence_length"]),
                "n_items": len(group),
                "n_correct_items": int(group["correct"].fillna(0).sum())
                if first["condition"] == "memory"
                else None,
                "correctness_mask": first["correctness_mask"],
            }
        )
    return pd.DataFrame.from_records(records)


def complete_block_summary(
    trials: pd.DataFrame, expected_trials_per_block: int = 18
) -> dict[str, int]:
    """Count complete blocks and identify one incomplete trailing block.

    The task design contains 18 sequences per complete block. A participant may
    have a few extra trailing passive-control sequences after the last complete
    block (observed for sub-042); these are reported and excluded rather than
    being misclassified as a tenth block. Incomplete interior blocks or gaps
    are rejected.
    """
    if trials.empty or "block" not in trials or "condition" not in trials:
        raise ValueError("Cannot audit an empty or malformed trial table")
    counts = trials.groupby("block", sort=True).size().astype(int)
    block_ids = [int(x) for x in counts.index]
    if block_ids != list(range(1, max(block_ids) + 1)):
        raise ValueError(f"Non-consecutive block IDs: {block_ids}")

    n_complete = 0
    partial_tail = 0
    for block, count in counts.items():
        block = int(block)
        count = int(count)
        if count == expected_trials_per_block and partial_tail == 0:
            n_complete += 1
        elif 0 < count < expected_trials_per_block and block == block_ids[-1]:
            partial_tail = count
        else:
            raise ValueError(
                f"Block {block} has {count} sequences; only a single incomplete "
                "trailing block is allowed"
            )
    if n_complete == 0:
        raise ValueError("No complete 18-sequence block found")

    tail = trials.loc[trials.block == (n_complete + 1)] if partial_tail else trials.iloc[0:0]
    return {
        "n_complete_blocks": n_complete,
        "partial_tail_trial_count": partial_tail,
        "partial_tail_memory_trials": int((tail.condition == "memory").sum()),
        "partial_tail_control_trials": int((tail.condition == "control").sum()),
    }
