#!/usr/bin/env python3
"""Verify BIDS event sample coordinates against real sub-042 EEGLAB samples."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from cogsci_network_stability.events import item_metadata


def run(*args: str, cwd: Path) -> str:
    result = subprocess.run(
        list(args), cwd=cwd, check=True, text=True, capture_output=True
    )
    return result.stdout.strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_event_sample_coordinates(
    events: pd.DataFrame,
    *,
    participant_id: str,
    sfreq: float,
    first_samp: int,
    n_times: int,
) -> dict[str, object]:
    """Check all event coordinates and choose item anchors at start/middle/end."""
    onset = pd.to_numeric(events["onset"], errors="coerce")
    source_sample = pd.to_numeric(events["sample"], errors="coerce")
    finite = onset.notna() & source_sample.notna()
    if not finite.all():
        bad = events.index[~finite].tolist()[:10]
        raise ValueError(f"{participant_id}: missing/non-numeric onset or sample rows {bad}")
    discrepancy = (source_sample - onset * float(sfreq)).abs()
    max_discrepancy = float(discrepancy.max())
    rounded = np.rint(source_sample.to_numpy(dtype=float)).astype(int)
    offsets = rounded - source_sample.to_numpy(dtype=float)
    if np.max(np.abs(offsets)) > 0.5000001:
        raise ValueError(f"{participant_id}: event coordinate farther than half a sample from integer")
    lower = int(first_samp)
    upper = int(first_samp + n_times)
    if np.any(rounded < lower) or np.any(rounded >= upper):
        bad = np.flatnonzero((rounded < lower) | (rounded >= upper))[:10].tolist()
        raise ValueError(f"{participant_id}: rounded event coordinates outside raw: {bad}")

    item_rows = item_metadata(events, participant_id)
    item_rows = item_rows.sort_values("onset").reset_index(drop=True)
    if len(item_rows) < 3:
        raise ValueError(f"{participant_id}: fewer than three task-item events")
    pick = {
        "start": 0,
        "middle": len(item_rows) // 2,
        "end": len(item_rows) - 1,
    }
    anchors = []
    for label, row_idx in pick.items():
        row = item_rows.iloc[row_idx]
        sample_float = float(row["sample"])
        sample_index = int(np.rint(sample_float))
        anchors.append({
            "segment": label,
            "source_event_row_index": int(row["source_event_row_index"]),
            "trial_number": int(row["trial_number"]),
            "block": int(row["block"]),
            "position": int(row["position"]),
            "onset_seconds": float(row["onset"]),
            "source_sample_float": sample_float,
            "sample_index_used": sample_index,
            "rounding_offset_samples": float(sample_index - sample_float),
            "raw_relative_index": sample_index - lower,
        })

    status = events.loc[
        events["trial_type"].astype(str).str.upper() == "STATUS"
    ].copy()
    noninteger = status.loc[
        (pd.to_numeric(status["sample"], errors="coerce")
         - pd.to_numeric(status["sample"], errors="coerce").round()).abs() > 1e-8
    ]
    fractional_status = []
    for row_idx, row in noninteger.iterrows():
        sample_float = float(row["sample"])
        sample_index = int(np.rint(sample_float))
        fractional_status.append({
            "source_event_row_index": int(row_idx),
            "onset_seconds": float(row["onset"]),
            "source_sample_float": sample_float,
            "sample_index_used": sample_index,
            "rounding_offset_samples": float(sample_index - sample_float),
            "within_raw_range": lower <= sample_index < upper,
        })
    return {
        "participant_id": participant_id,
        "sampling_rate_hz": float(sfreq),
        "raw_first_samp": lower,
        "raw_n_times": int(n_times),
        "raw_duration_seconds": float(n_times / sfreq),
        "n_events": int(len(events)),
        "n_task_item_events": int(len(item_rows)),
        "n_status_rows": int(len(status)),
        "n_fractional_status_rows": int(len(fractional_status)),
        "maximum_sample_onset_discrepancy_samples": max_discrepancy,
        "maximum_rounding_offset_samples": float(np.max(np.abs(offsets))),
        "fractional_status_rows": fractional_status,
        "anchors": anchors,
    }


def verify_waveform_anchors(raw, anchors: list[dict[str, object]]) -> list[dict[str, object]]:
    """Read only one short, single-channel window near each anchor event."""
    eeg_names = [
        name for name, kind in zip(raw.ch_names, raw.get_channel_types())
        if kind == "eeg"
    ]
    if not eeg_names:
        raise ValueError("No EEG channels found in the raw recording")
    channel = eeg_names[0]
    results = []
    for anchor in anchors:
        center = int(anchor["raw_relative_index"])
        start = max(0, center - 20)
        stop = min(raw.n_times, center + 20)
        segment = raw.get_data(picks=[channel], start=start, stop=stop)
        if segment.shape != (1, stop - start) or not np.isfinite(segment).all():
            raise ValueError(f"{anchor['segment']}: raw waveform read was non-finite or mis-shaped")
        results.append({
            "segment": anchor["segment"],
            "channel": channel,
            "start_sample_relative": start,
            "stop_sample_relative_exclusive": stop,
            "n_samples_read": int(segment.shape[1]),
            "all_finite": bool(np.isfinite(segment).all()),
            "std_volts": float(np.std(segment)),
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bids-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--participant", default="sub-042")
    args = parser.parse_args()
    root = args.bids_root.resolve()
    if run("git", "describe", "--tags", "--exact-match", cwd=root) != "1.0.6":
        raise ValueError("Expected ds003838 snapshot 1.0.6")

    eeg_dir = root / args.participant / "eeg"
    set_files = sorted(eeg_dir.glob("*_task-memory_eeg.set"))
    event_files = sorted(eeg_dir.glob("*_task-memory_events.tsv"))
    if len(set_files) != 1 or len(event_files) != 1:
        raise FileNotFoundError("Expected exactly one memory .set and one events.tsv")
    set_path, event_path = set_files[0], event_files[0]
    annex_key = run("git", "annex", "lookupkey", str(set_path.relative_to(root)), cwd=root)
    run(
        "datalad", "get",
        str(event_path.relative_to(root)),
        str(set_path.relative_to(root)),
        cwd=root,
    )

    raw = None
    try:
        import mne
        events = pd.read_csv(event_path, sep="\t", dtype={"value": str})
        raw = mne.io.read_raw_eeglab(set_path, preload=False, verbose="ERROR")
        summary = audit_event_sample_coordinates(
            events,
            participant_id=args.participant,
            sfreq=float(raw.info["sfreq"]),
            first_samp=int(raw.first_samp),
            n_times=int(raw.n_times),
        )
        summary["waveform_anchors"] = verify_waveform_anchors(raw, summary["anchors"])
        summary["dataset_snapshot"] = "1.0.6"
        summary["dataset_git_commit"] = run("git", "rev-parse", "HEAD", cwd=root)
        summary["raw_eeg_file_bytes"] = int(set_path.stat().st_size)
        summary["raw_eeg_annex_key"] = annex_key
        summary["events_tsv_sha256"] = sha256(event_path)
        summary["raw_eeg_payload_copied_to_output"] = False
        summary["status"] = "metadata_and_real_waveform_anchor_checks_passed"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    finally:
        if raw is not None:
            raw.close()
        run("datalad", "drop", str(set_path.relative_to(root)), cwd=root)


if __name__ == "__main__":
    main()
