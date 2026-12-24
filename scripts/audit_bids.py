#!/usr/bin/env python3
"""Build the blueprint's auditable BIDS, event-code, and trial-level manifests."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from cogsci_network_stability.behavior import (
    read_behavior_tsv, reconcile_behavior, score_from_transcription,
)
from cogsci_network_stability.events import (
    complete_block_summary,
    item_metadata,
    parse_item_label,
    trial_table,
    validate_event_codebook,
)
from cogsci_network_stability.splits import validate_block_design


def find_one(folder: Path, pattern: str) -> Path | None:
    hits = sorted(folder.glob(pattern)) if folder.exists() else []
    return hits[0] if len(hits) == 1 else None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()



def annex_key(path: Path, root: Path) -> str | None:
    """Return the DataLad/git-annex content key without fetching raw payload bytes."""
    try:
        result = subprocess.run(
            ["git", "annex", "lookupkey", str(path.relative_to(root))],
            cwd=root,
            check=True,
            text=True,
            capture_output=True,
        )
        return result.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def source_file_record(path: Path, root: Path) -> dict[str, object]:
    return {
        "path": str(path.relative_to(root)),
        "sha256": sha256(path),
        "size_bytes": int(path.stat().st_size),
    }


def git_provenance(root: Path) -> dict[str, str | None]:
    def get(*args: str) -> str | None:
        try:
            result = subprocess.run(
                list(args), cwd=root, check=True, text=True, capture_output=True
            )
            return result.stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    return {
        "dataset_tag": get("git", "describe", "--tags", "--exact-match"),
        "dataset_git_commit": get("git", "rev-parse", "HEAD"),
    }


def _missing_text(value: object) -> bool:
    if value is None or pd.isna(value):
        return True
    return str(value).strip().lower() in {"", "n/a", "na", "nan", "none"}


def _trial_manifest(
    trials: pd.DataFrame,
    behavior_join: pd.DataFrame,
    *,
    participant_id: str,
    events_path: Path,
    behavior_path: Path,
    n_complete_blocks: int,
) -> pd.DataFrame:
    """Combine all event trials with their behavior rows and explicit validity flags."""
    joined = behavior_join.rename(
        columns={"trial": "trial_number", "condition": "behavior_sequence_length"}
    )
    behavior_columns = [
        "trial_number", "behavior_sequence_length", "sequence", "response",
        "partialScore", "triggerCorrect", "_merge",
    ]
    frame = trials.merge(
        joined[behavior_columns],
        on="trial_number",
        how="left",
        validate="one_to_one",
    )
    frame["participant_id"] = participant_id
    frame["source_events_file"] = str(events_path)
    frame["source_behavior_file"] = str(behavior_path)
    frame["event_onset_units"] = "seconds"
    frame["event_sample_units"] = "samples"
    frame["complete_block"] = frame["block"].astype(int) <= int(n_complete_blocks)
    frame["event_sequence_valid"] = (
        frame["n_items"].astype(int) == frame["sequence_length"].astype(int)
    )
    frame["behavior_expected"] = frame["condition"].astype(str) == "memory"
    frame["behavior_row_present"] = (frame["_merge"].astype(str) == "both").astype("boolean")
    frame["verbatim_response_available"] = (~frame["response"].map(_missing_text)).astype("boolean")
    frame["recomputed_transcription_score"] = pd.Series(
        pd.NA, index=frame.index, dtype="Int64"
    )
    frame["transcription_score_matches_partial"] = pd.Series(
        pd.NA, index=frame.index, dtype="boolean"
    )
    frame["behavior_length_matches_events"] = pd.Series(True, index=frame.index, dtype="boolean")
    frame["trigger_mask_matches_events"] = pd.Series(True, index=frame.index, dtype="boolean")
    frame["partial_score_matches_trigger"] = pd.Series(True, index=frame.index, dtype="boolean")

    memory_mask = frame["behavior_expected"].astype(bool)
    # Behavior columns are not applicable to passive-listening trials; do not
    # encode "no behavior row" as missing transcription for the negative control.
    for column in (
        "behavior_row_present", "verbatim_response_available",
        "behavior_length_matches_events", "trigger_mask_matches_events",
        "partial_score_matches_trigger",
    ):
        frame.loc[~memory_mask, column] = pd.NA
    behavior_length = pd.to_numeric(
        frame["behavior_sequence_length"], errors="coerce"
    )
    frame.loc[memory_mask, "behavior_length_matches_events"] = (
        behavior_length.loc[memory_mask]
        == pd.to_numeric(frame.loc[memory_mask, "sequence_length"], errors="coerce")
    ).fillna(False)
    trigger = frame["triggerCorrect"].fillna("").astype(str)
    frame.loc[memory_mask, "trigger_mask_matches_events"] = (
        trigger.loc[memory_mask]
        == frame.loc[memory_mask, "correctness_mask"].fillna("").astype(str)
    )
    score_from_trigger = trigger.map(lambda value: sum(char == "1" for char in value))
    partial_score = pd.to_numeric(frame["partialScore"], errors="coerce")
    frame.loc[memory_mask, "partial_score_matches_trigger"] = (
        score_from_trigger.loc[memory_mask] == partial_score.loc[memory_mask]
    ).fillna(False)
    for row_index in frame.index[memory_mask & frame["verbatim_response_available"].fillna(False)]:
        recomputed = score_from_transcription(
            frame.at[row_index, "sequence"], frame.at[row_index, "response"]
        )
        frame.at[row_index, "recomputed_transcription_score"] = int(recomputed)
        frame.at[row_index, "transcription_score_matches_partial"] = (
            int(recomputed) == int(partial_score.at[row_index])
        )

    frame.loc[~memory_mask, [
        "recomputed_transcription_score", "transcription_score_matches_partial"
    ]] = pd.NA
    frame["behavior_valid"] = True
    memory_valid = (
        frame.loc[memory_mask, "behavior_row_present"]
        & frame.loc[memory_mask, "behavior_length_matches_events"]
        & frame.loc[memory_mask, "trigger_mask_matches_events"]
        & frame.loc[memory_mask, "partial_score_matches_trigger"]
    )
    frame.loc[memory_mask, "behavior_valid"] = memory_valid
    frame["valid_for_primary_analysis"] = (
        frame["complete_block"]
        & frame["event_sequence_valid"]
        & frame["behavior_valid"]
    )

    reasons = pd.Series("", index=frame.index, dtype="object")
    reasons.loc[~frame["complete_block"]] = "partial_trailing_block"
    reasons.loc[frame["complete_block"] & ~frame["event_sequence_valid"]] = (
        "incomplete_or_misordered_event_sequence"
    )
    reasons.loc[
        frame["complete_block"]
        & frame["behavior_expected"]
        & ~frame["behavior_row_present"]
    ] = "missing_behavior_row"
    reasons.loc[
        frame["complete_block"]
        & frame["behavior_expected"]
        & frame["behavior_row_present"]
        & ~frame["behavior_length_matches_events"]
    ] = "behavior_sequence_length_mismatch"
    reasons.loc[
        frame["complete_block"]
        & frame["behavior_expected"]
        & frame["behavior_row_present"]
        & ~frame["trigger_mask_matches_events"]
    ] = "trigger_correct_mask_mismatch"
    reasons.loc[
        frame["complete_block"]
        & frame["behavior_expected"]
        & frame["behavior_row_present"]
        & ~frame["partial_score_matches_trigger"]
    ] = "partial_score_trigger_mismatch"
    frame["exclusion_reason"] = reasons
    return frame



def retention_by_participant_condition(trial_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize usable-trial retention and transcript missingness per participant/cell."""
    required = {
        "participant_id", "condition", "sequence_length", "trial_number",
        "valid_for_primary_analysis", "complete_block", "verbatim_response_available",
        "behavior_expected", "behavior_valid",
    }
    missing = required.difference(trial_df.columns)
    if missing:
        raise ValueError(f"Trial manifest missing retention fields: {sorted(missing)}")
    if trial_df.empty:
        return pd.DataFrame(columns=[
            "participant_id", "condition", "sequence_length", "n_trials",
            "n_valid_trials", "n_partial_tail_trials",
            "n_missing_verbatim_responses", "n_behavior_invalid_trials",
            "retention_rate",
        ])
    frame = trial_df.copy()
    frame["missing_verbatim_memory_response"] = (
        frame["behavior_expected"].astype(bool)
        & ~frame["verbatim_response_available"].fillna(False).astype(bool)
    )
    retention = (
        frame.groupby(
            ["participant_id", "condition", "sequence_length"],
            dropna=False,
            sort=True,
        )
        .agg(
            n_trials=("trial_number", "size"),
            n_valid_trials=("valid_for_primary_analysis", "sum"),
            n_partial_tail_trials=("complete_block", lambda x: int((~x).sum())),
            n_missing_verbatim_responses=("missing_verbatim_memory_response", "sum"),
            n_behavior_invalid_trials=("behavior_valid", lambda x: int((~x).sum())),
        )
        .reset_index()
    )
    retention["retention_rate"] = (
        retention["n_valid_trials"] / retention["n_trials"]
    )
    return retention


def raw_event_manifest(
    events: pd.DataFrame,
    item_df: pd.DataFrame,
    *,
    participant_id: str,
    events_path: Path,
) -> pd.DataFrame:
    """Preserve every raw BIDS row, including non-task STATUS/boundary markers."""
    frame = events.copy().reset_index(drop=True)
    frame["source_event_row_index"] = np.arange(len(frame), dtype=int)
    frame["participant_id"] = participant_id
    frame["source_events_file"] = str(events_path)
    frame["event_onset_units"] = "seconds"
    frame["event_sample_units"] = "samples"
    frame["source_sample_float"] = pd.to_numeric(frame["sample"], errors="coerce")
    finite = frame["source_sample_float"].notna()
    frame["sample_index_used"] = pd.Series(pd.NA, index=frame.index, dtype="Int64")
    frame.loc[finite, "sample_index_used"] = np.rint(
        frame.loc[finite, "source_sample_float"].to_numpy(dtype=float)
    ).astype(int)
    frame["sample_rounding_offset_samples"] = (
        frame["sample_index_used"].astype("Float64")
        - frame["source_sample_float"].astype("Float64")
    )
    frame["is_task_item"] = frame["trial_type"].map(
        lambda value: parse_item_label(value) is not None
    )
    frame["is_boundary_marker"] = (
        frame["trial_type"].astype(str).str.upper() == "STATUS"
    )
    frame["event_valid"] = frame["is_task_item"] | frame["is_boundary_marker"]
    frame["valid_for_primary_analysis"] = pd.Series(
        pd.NA, index=frame.index, dtype="boolean"
    )
    frame["exclusion_reason"] = "non_task_event"
    frame.loc[frame["is_boundary_marker"], "exclusion_reason"] = "status_boundary_marker"

    flags = item_df[[
        "source_event_row_index", "block", "trial_number",
        "complete_block", "valid_for_primary_analysis", "exclusion_reason",
    ]].rename(columns={
        "valid_for_primary_analysis": "item_valid_for_primary_analysis",
        "exclusion_reason": "item_exclusion_reason",
    })
    frame = frame.merge(
        flags, on="source_event_row_index", how="left", validate="one_to_one"
    )
    task_mask = frame["is_task_item"]
    if frame.loc[task_mask, "item_valid_for_primary_analysis"].isna().any():
        raise RuntimeError(f"{participant_id}: raw event/task item mapping is incomplete")
    frame.loc[task_mask, "valid_for_primary_analysis"] = (
        frame.loc[task_mask, "item_valid_for_primary_analysis"].astype(bool)
    )
    frame.loc[task_mask, "exclusion_reason"] = (
        frame.loc[task_mask, "item_exclusion_reason"].fillna("")
    )
    return frame


def audit_subject(
    root: Path, participant_id: str
) -> tuple[dict, list[dict], list[dict], list[dict], list[dict], dict | None]:
    subject_dir = root / participant_id
    eeg_dir, beh_dir = subject_dir / "eeg", subject_dir / "beh"
    events_path = find_one(eeg_dir, "*_task-memory_events.tsv")
    events_json_path = find_one(eeg_dir, "*_task-memory_events.json")
    behavior_path = find_one(beh_dir, "*_task-memory_beh.tsv")
    eeg_json_path = find_one(eeg_dir, "*_task-memory_eeg.json")
    set_path = find_one(eeg_dir, "*_task-memory_eeg.set")
    result: dict[str, object] = {"participant_id": participant_id, "status": "ok"}
    trial_rows: list[dict] = []
    item_rows: list[dict] = []
    raw_event_rows: list[dict] = []
    orphan_behavior_rows: list[dict] = []

    required = (events_path, events_json_path, behavior_path, eeg_json_path, set_path)
    if any(path is None for path in required):
        result.update(
            status="missing_event_codebook_behavior_sidecar_or_raw_eeg",
            n_complete_blocks=0,
        )
        return result, trial_rows, item_rows, raw_event_rows, orphan_behavior_rows, None

    assert events_path is not None
    assert events_json_path is not None
    assert behavior_path is not None
    assert eeg_json_path is not None
    assert set_path is not None
    if not (set_path.is_file() or set_path.is_symlink()):
        result.update(status="missing_raw_eeg_pointer", n_complete_blocks=0)
        return result, trial_rows, item_rows, raw_event_rows, orphan_behavior_rows, None

    events = pd.read_csv(events_path, sep="\t", dtype={"value": str})
    events_sidecar = json.loads(events_json_path.read_text(encoding="utf-8"))
    onset_units = str(events_sidecar.get("onset", {}).get("Units", "")).strip().lower()
    if onset_units != "seconds":
        raise ValueError(f"{participant_id}: expected BIDS event onset units seconds, found {onset_units!r}")
    event_dictionary = validate_event_codebook(events, events_sidecar)
    eeg_meta = json.loads(eeg_json_path.read_text(encoding="utf-8"))
    sfreq = float(eeg_meta["SamplingFrequency"])

    event_onsets = pd.to_numeric(events["onset"], errors="coerce")
    event_samples = pd.to_numeric(events["sample"], errors="coerce")
    finite_timing = event_onsets.notna() & event_samples.notna()
    if not finite_timing.any():
        raise ValueError(f"{participant_id}: no finite event onset/sample pairs")
    sample_error = (
        event_samples.loc[finite_timing]
        - event_onsets.loc[finite_timing] * sfreq
    ).abs()
    max_sample_error = float(sample_error.max())
    max_time_error_s = max_sample_error / sfreq
    n_timing_rows = len(sample_error)
    segment_checks: dict[str, float] = {}
    segment_indices = {
        "start": range(0, min(5, n_timing_rows)),
        "middle": range(max(0, n_timing_rows // 2 - 2), min(n_timing_rows, n_timing_rows // 2 + 3)),
        "end": range(max(0, n_timing_rows - 5), n_timing_rows),
    }
    for label, indices in segment_indices.items():
        segment_error = sample_error.iloc[list(indices)]
        segment_checks[f"{label}_max_error_samples"] = (
            float(segment_error.max()) if not segment_error.empty else float("nan")
        )
    sample_values = pd.to_numeric(events.loc[finite_timing, "sample"], errors="coerce")
    sample_rounding_offsets = (sample_values - sample_values.round()).abs()
    max_sample_rounding_offset = float(sample_rounding_offsets.max())
    # MNE requires integer sample indices. BIDS stores source timing as a
    # floating sample coordinate; ds003838 sub-042 includes one .5-sample
    # value. It is valid when onset/sample timing agrees and is rounded to
    # nearest sample (ties to even) before epoching.
    if max_sample_rounding_offset > 0.5000001:
        raise ValueError(
            f"{participant_id}: event sample coordinate is more than half a sample from an integer"
        )

    behavior = read_behavior_tsv(behavior_path)
    items = item_metadata(events, participant_id)
    trials = trial_table(items)
    block_summary = complete_block_summary(trials)
    n_complete_blocks = int(block_summary["n_complete_blocks"])
    complete_items = items.loc[items.block <= n_complete_blocks].copy()
    complete_trials = trials.loc[trials.block <= n_complete_blocks].copy()
    block_check = validate_block_design(complete_trials)

    behavior_trial = pd.to_numeric(behavior["trial"], errors="coerce")
    tail_behavior_mask = behavior_trial > n_complete_blocks * 18
    excluded_tail_behavior_rows = int(tail_behavior_mask.sum())
    behavior_complete = behavior.loc[~tail_behavior_mask].copy()
    merged, behavior_qc = reconcile_behavior(complete_items, behavior_complete)
    behavior_qc["excluded_partial_tail_behavior_rows"] = excluded_tail_behavior_rows

    trial_df = _trial_manifest(
        trials,
        merged,
        participant_id=participant_id,
        events_path=events_path,
        behavior_path=behavior_path,
        n_complete_blocks=n_complete_blocks,
    )
    orphan_behavior = merged.loc[merged["_merge"].astype(str) == "right_only"].copy()
    if not orphan_behavior.empty:
        orphan_behavior["participant_id"] = participant_id
        orphan_behavior["source_behavior_file"] = str(behavior_path)
        orphan_behavior_rows.extend(orphan_behavior.to_dict("records"))

    # Preserve every raw task-item event and its original BIDS row, timing,
    # trigger, trial position, and explicit complete/partial-block status.
    item_df = items.copy()
    item_df["participant_id"] = participant_id
    item_df["source_events_file"] = str(events_path)
    item_df["event_onset_units"] = "seconds"
    item_df["event_sample_units"] = "samples"
    item_df["source_sample_float"] = pd.to_numeric(item_df["sample"], errors="raise")
    item_df["sample_index_used"] = np.rint(
        item_df["source_sample_float"].to_numpy(dtype=float)
    ).astype(int)
    item_df["sample_rounding_offset_samples"] = (
        item_df["sample_index_used"] - item_df["source_sample_float"]
    )
    item_df["complete_block"] = item_df["block"].astype(int) <= n_complete_blocks
    item_df["event_valid"] = True
    trial_flags = trial_df[[
        "trial_number", "valid_for_primary_analysis", "exclusion_reason"
    ]].rename(columns={
        "valid_for_primary_analysis": "trial_valid_for_primary_analysis",
        "exclusion_reason": "trial_exclusion_reason",
    })
    item_df = item_df.merge(
        trial_flags, on="trial_number", how="left", validate="many_to_one"
    )
    if item_df["trial_valid_for_primary_analysis"].isna().any():
        raise RuntimeError(f"{participant_id}: item-to-trial validity propagation failed")
    item_df["valid_for_primary_analysis"] = (
        item_df["complete_block"] & item_df["trial_valid_for_primary_analysis"]
    )
    item_df["exclusion_reason"] = item_df["trial_exclusion_reason"].fillna("")
    raw_events_df = raw_event_manifest(
        events,
        item_df,
        participant_id=participant_id,
        events_path=events_path,
    )
    raw_event_rows.extend(raw_events_df.to_dict("records"))

    if not block_check["valid"]:
        result["status"] = "block_design_qc_failed"
    if behavior_qc["unmatched_behavior_or_event_trials"] > 0:
        result["status"] = "event_behavior_alignment_failed"
    if n_complete_blocks not in (8, 9):
        result["status"] = "unexpected_complete_block_count"

    result.update({
        "n_event_rows": int(len(events)),
        "n_item_events": int(len(items)),
        "n_event_trials": int(len(trials)),
        "raw_eeg_set_present": True,
        "raw_eeg_pointer_size_bytes": int(set_path.lstat().st_size),
        "raw_eeg_annex_key": annex_key(set_path, root),
        "raw_eeg_relpath": str(set_path.relative_to(root)),
        "sampling_frequency_hz": sfreq,
        "eeg_channel_count": int(eeg_meta.get("EEGChannelCount", -1)),
        "reference": eeg_meta.get("EEGReference", "unknown"),
        "power_line_frequency_hz": eeg_meta.get("PowerLineFrequency", "unknown"),
        "max_sample_onset_error_samples": max_sample_error,
        "max_sample_onset_error_s": max_time_error_s,
        "onset_units_from_events_sidecar": onset_units,
        "n_noninteger_event_sample_values": int((sample_rounding_offsets > 1e-8).sum()),
        "max_event_sample_rounding_offset_samples": max_sample_rounding_offset,
        "event_sample_rounding_policy": "numpy.rint: nearest sample; ties to even",
        **segment_checks,
        "n_complete_blocks": n_complete_blocks,
        "n_partial_tail_trials": int(block_summary["partial_tail_trial_count"]),
        "partial_tail_memory_trials": int(block_summary["partial_tail_memory_trials"]),
        "partial_tail_control_trials": int(block_summary["partial_tail_control_trials"]),
        "n_memory_trials_complete": int((complete_trials.condition == "memory").sum()),
        "n_control_trials_complete": int((complete_trials.condition == "control").sum()),
        "block_design_valid": bool(block_check["valid"]),
        "block_design_errors": json.dumps(block_check["errors"], ensure_ascii=False),
        "events_tsv_sha256": sha256(events_path),
        "events_json_sha256": sha256(events_json_path),
        "behavior_tsv_sha256": sha256(behavior_path),
        "eeg_json_sha256": sha256(eeg_json_path),
        **behavior_qc,
    })

    trial_rows.extend(trial_df.to_dict("records"))
    item_rows.extend(item_df.to_dict("records"))
    return result, trial_rows, item_rows, raw_event_rows, orphan_behavior_rows, {
        "sidecar": events_sidecar,
        "mapping": event_dictionary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bids-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    root = args.bids_root.resolve()
    participants_path = root / "participants.tsv"
    description_path = root / "dataset_description.json"
    if not participants_path.is_file() or not description_path.is_file():
        raise FileNotFoundError("BIDS root requires participants.tsv and dataset_description.json")
    participants = pd.read_csv(participants_path, sep="\t", dtype=str)
    if not {"participant_id", "EEG_excluded"}.issubset(participants.columns):
        raise ValueError("participants.tsv must contain participant_id and EEG_excluded")
    description = json.loads(description_path.read_text(encoding="utf-8"))
    git = git_provenance(root)

    subject_reports: list[dict] = []
    all_trials: list[dict] = []
    all_items: list[dict] = []
    all_raw_events: list[dict] = []
    all_orphans: list[dict] = []
    dictionary_sidecar: dict | None = None
    dictionary_counts: dict[tuple[str, str], dict[str, object]] = {}

    for row in participants.to_dict("records"):
        participant_id = str(row["participant_id"])
        eeg_excluded = str(row.get("EEG_excluded", "")).lower() == "yes"
        if eeg_excluded:
            subject_reports.append({
                "participant_id": participant_id,
                "status": "EEG_excluded_in_source",
                "n_complete_blocks": 0,
            })
            continue
        try:
            report, trials, items, raw_events, orphans, dictionary = audit_subject(root, participant_id)
        except Exception as exc:  # noqa: BLE001 - record per-subject failure and continue auditably
            report = {
                "participant_id": participant_id,
                "status": "audit_error",
                "n_complete_blocks": 0,
                "error": f"{type(exc).__name__}: {exc}",
            }
            trials, items, raw_events, orphans, dictionary = [], [], [], [], None
        subject_reports.append(report)
        all_trials.extend(trials)
        all_items.extend(items)
        all_raw_events.extend(raw_events)
        all_orphans.extend(orphans)

        if dictionary is not None:
            current_sidecar = dictionary["sidecar"]
            if dictionary_sidecar is None:
                dictionary_sidecar = current_sidecar
            elif json.dumps(
                dictionary_sidecar.get("value", {}).get("Levels", {}),
                sort_keys=True,
            ) != json.dumps(
                current_sidecar.get("value", {}).get("Levels", {}),
                sort_keys=True,
            ):
                raise ValueError(f"{participant_id}: event trigger codebook differs from cohort codebook")
            for entry in dictionary["mapping"]:
                key = (str(entry.get("value") or ""), str(entry["trial_type"]))
                record = dictionary_counts.get(key)
                if record is None:
                    record = {
                        **entry,
                        "n_observed_total": 0,
                        "n_participants_observed": 0,
                    }
                    dictionary_counts[key] = record
                record["n_observed_total"] += int(entry["n_observed"])
                record["n_participants_observed"] += 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_df = pd.DataFrame(subject_reports)
    trial_df = pd.DataFrame(all_trials)
    item_df = pd.DataFrame(all_items)
    raw_event_df = pd.DataFrame(all_raw_events)
    orphan_df = pd.DataFrame(all_orphans)
    report_df.to_csv(args.out_dir / "participant_qc.csv", index=False)
    trial_df.to_csv(args.out_dir / "trial_manifest.csv", index=False)
    item_df.to_csv(args.out_dir / "item_event_manifest.csv", index=False)
    raw_event_df.to_csv(args.out_dir / "raw_event_manifest.csv", index=False)
    orphan_df.to_csv(args.out_dir / "behavior_event_orphans.csv", index=False)

    # Blueprint deliverable: retention by participant, condition and list length.
    retention = retention_by_participant_condition(trial_df)
    retention.to_csv(
        args.out_dir / "retention_by_participant_condition.csv", index=False
    )

    if dictionary_sidecar is None:
        raise RuntimeError("No participant event codebook was successfully audited")
    dictionary_payload = {
        "dataset_snapshot": git.get("dataset_tag"),
        "source_sidecar_pattern": "sub-*/eeg/sub-*_task-memory_events.json",
        "columns": dictionary_sidecar,
        "observed_trial_type_to_trigger_crosswalk": [
            dictionary_counts[key] for key in sorted(dictionary_counts)
        ],
    }
    dictionary_path = args.out_dir / "event_dictionary.json"
    dictionary_path.write_text(
        json.dumps(dictionary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    eligible_mask = report_df["status"] != "EEG_excluded_in_source"
    eligible_reports = report_df.loc[eligible_mask]
    complete9 = int(
        ((eligible_reports["n_complete_blocks"] == 9) & (eligible_reports["status"] == "ok")).sum()
    )
    complete8 = int(
        ((eligible_reports["n_complete_blocks"] == 8) & (eligible_reports["status"] == "ok")).sum()
    )
    source_excluded = int(
        (participants["EEG_excluded"].fillna("").str.lower() == "yes").sum()
    )
    summary = {
        "participants_in_tsv": int(len(participants)),
        "eeg_excluded_in_source": source_excluded,
        "eeg_eligible_candidates": int(len(eligible_reports)),
        "raw_eeg_set_present_subjects": int(
            eligible_reports.get("raw_eeg_set_present", pd.Series(dtype=bool)).fillna(False).sum()
        ),
        "complete_9_block_subjects": complete9,
        "complete_8_block_subjects": complete8,
        "qc_status_counts": report_df["status"].value_counts().to_dict(),
        "n_item_event_rows": int(len(item_df)),
        "n_raw_event_rows": int(len(raw_event_df)),
        "n_non_task_event_rows": int((~raw_event_df["is_task_item"]).sum()),
        "n_status_boundary_rows": int(raw_event_df["is_boundary_marker"].sum()),
        "n_trial_rows": int(len(trial_df)),
        "n_behavior_event_orphans": int(len(orphan_df)),
        "n_primary_valid_trial_rows": int(
            trial_df["valid_for_primary_analysis"].fillna(False).astype(bool).sum()
        ),
        "n_primary_excluded_trial_rows": int(
            (~trial_df["valid_for_primary_analysis"].fillna(False).astype(bool)).sum()
        ),
        "n_missing_verbatim_memory_responses": int(
            eligible_reports["missing_verbatim_responses"].fillna(0).sum()
        ),
        "n_unmatched_behavior_or_event_trials": int(
            eligible_reports["unmatched_behavior_or_event_trials"].fillna(0).sum()
        ),
        "n_score_trigger_mismatches": int(
            eligible_reports["score_trigger_mismatches"].fillna(0).sum()
        ),
        "n_transcription_vs_partial_score_mismatches": int(
            eligible_reports["transcription_vs_partial_score_mismatches"].fillna(0).sum()
        ),
        "n_event_trigger_mask_mismatches": int(
            eligible_reports["event_trigger_mask_mismatches"].fillna(0).sum()
        ),
        "maximum_sample_onset_error_samples": float(
            eligible_reports["max_sample_onset_error_samples"].max()
        ),
        "maximum_sample_rounding_offset_samples": float(
            eligible_reports["max_event_sample_rounding_offset_samples"].max()
        ),
        "n_noninteger_event_sample_values": int(
            eligible_reports["n_noninteger_event_sample_values"].fillna(0).sum()
        ),
        "maximum_start_alignment_error_samples": float(
            eligible_reports["start_max_error_samples"].max()
        ),
        "maximum_middle_alignment_error_samples": float(
            eligible_reports["middle_max_error_samples"].max()
        ),
        "maximum_end_alignment_error_samples": float(
            eligible_reports["end_max_error_samples"].max()
        ),
        "retention_table_rows": int(len(retention)),
        "raw_data_not_copied": True,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    outputs = {}
    for output_path in sorted(args.out_dir.iterdir()):
        if output_path.is_file() and output_path.name != "data_manifest.json":
            outputs[output_path.name] = {
                "sha256": sha256(output_path),
                "size_bytes": int(output_path.stat().st_size),
            }
    manifest = {
        "dataset_name": description.get("Name"),
        "dataset_tag": git.get("dataset_tag"),
        "dataset_git_commit": git.get("dataset_git_commit"),
        "dataset_doi": description.get("DatasetDOI"),
        "license": description.get("License"),
        "bids_version": description.get("BIDSVersion"),
        "references_and_links": description.get("ReferencesAndLinks", []),
        "how_to_acknowledge": description.get("HowToAcknowledge"),
        "audit_generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_files": {
            "participants_tsv": source_file_record(participants_path, root),
            "dataset_description_json": source_file_record(description_path, root),
        },
        "outputs": outputs,
        "raw_eeg_copied_to_output": False,
        "notes": [
            "The original source is pinned by dataset_tag and dataset_git_commit.",
            "Raw EEG remains in the DataLad/OpenNeuro source; only derived, de-identified tables are written here.",
            "Raw event manifest preserves every events.tsv row, including non-task STATUS/boundary rows, original row index, onset/duration, source sample coordinate, rounded sample index, rounding offset, trial_type, and trigger value.",
            "Item event manifest is a task-item-only subset and preserves item-level trial/block membership and exclusion reasons.",
            "The event dictionary preserves the BIDS JSON Levels mapping and observed event-code crosswalk.",
            "Missing verbal transcriptions do not invalidate a trial when partialScore and triggerCorrect remain available and reconciled.",
        ],
    }
    (args.out_dir / "data_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
