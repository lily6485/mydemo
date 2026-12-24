#!/usr/bin/env python3
"""One-participant/one-block real-data smoke test of BIDS-to-theta-wPLI².

This deliberately uses only eight EEG sensors and block 1. It validates file
retrieval, event/behavior alignment, lazy EEGLAB reading, filtering, epoching,
and the connectivity estimator. It is not a study analysis or CV result.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import mne

from cogsci_network_stability.behavior import read_behavior_tsv, reconcile_behavior
from cogsci_network_stability.connectivity import debiased_wpli2
from cogsci_network_stability.eeg import make_epochs, select_balanced_item_events
from cogsci_network_stability.events import item_metadata
from cogsci_network_stability.preprocessing import (
    apply_average_reference,
    apply_source_paper_csd,
    assert_complete_eeg_montage,
    source_preprocessing_parameters,
)
from extract_connectivity import one_file


def run(*args: str, cwd: Path) -> str:
    return subprocess.run(
        list(args), cwd=cwd, check=True, text=True, capture_output=True
    ).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bids-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--participant-id", default="sub-032")
    parser.add_argument("--n-channels", type=int, default=8)
    parser.add_argument("--min-epochs", type=int, default=3)
    args = parser.parse_args()
    root = args.bids_root.resolve()
    snapshot = run("git", "describe", "--tags", "--exact-match", cwd=root)
    if snapshot != "1.0.6":
        raise ValueError(f"Expected OpenNeuro 1.0.6, found {snapshot!r}")

    pid = args.participant_id
    eeg_dir, beh_dir = root / pid / "eeg", root / pid / "beh"
    events_path = one_file(eeg_dir, "*_task-memory_events.tsv")
    behavior_path = one_file(beh_dir, "*_task-memory_beh.tsv")
    set_path = one_file(eeg_dir, "*_task-memory_eeg.set")
    channels_path = one_file(eeg_dir, "*_task-memory_channels.tsv")
    eeg_json_path = one_file(eeg_dir, "*_task-memory_eeg.json")
    eeg_sidecar = json.loads(eeg_json_path.read_text(encoding="utf-8"))
    channel_table = pd.read_csv(channels_path, sep="\t", dtype=str)
    eeg_channels = channel_table.loc[
        channel_table.type.str.upper() == "EEG", "name"
    ].dropna().tolist()
    if len(eeg_channels) < args.n_channels:
        raise ValueError("Not enough EEG sensors for the requested technical smoke test")
    channels = eeg_channels[:args.n_channels]

    rel = [
        str(events_path.relative_to(root)),
        str(behavior_path.relative_to(root)),
        str(set_path.relative_to(root)),
    ]
    run("datalad", "get", *rel, cwd=root)
    raw = None
    try:
        events = pd.read_csv(events_path, sep="\t")
        behavior = read_behavior_tsv(behavior_path)
        items = item_metadata(events, pid)
        _, behavior_qc = reconcile_behavior(items, behavior)
        if behavior_qc["unmatched_behavior_or_event_trials"]:
            raise ValueError(f"Unmatched behavior/events: {behavior_qc}")
        if behavior_qc["score_trigger_mismatches"] or behavior_qc["event_trigger_mask_mismatches"] or behavior_qc["sequence_or_mask_length_mismatches"]:
            raise ValueError(f"Behavior/event score mismatch: {behavior_qc}")

        selected = select_balanced_item_events(
            events, pid, blocks=[1], seed=20271223,
            common_positions=(1, 2, 3, 4, 5), trials_per_length=2,
        )
        raw = mne.io.read_raw_eeglab(set_path, preload=False, verbose="ERROR")
        montage_qc = assert_complete_eeg_montage(raw)
        if not np.isclose(raw.info["sfreq"], 1000.0):
            raise ValueError(f"Expected 1000 Hz, found {raw.info['sfreq']}")
        numeric_events = events.dropna(subset=["onset", "sample"]).copy()
        timing_error_samples = (
            pd.to_numeric(numeric_events["sample"], errors="raise")
            - pd.to_numeric(numeric_events["onset"], errors="raise") * raw.info["sfreq"]
        )
        raw_reference_status = str(raw.info["custom_ref_applied"])
        raw.pick(channels)
        raw.load_data()
        raw.filter(1.0, 45.0, picks="eeg", verbose="ERROR")
        apply_average_reference(raw)
        epochs = make_epochs(raw, selected, tmin=0.1, tmax=1.9)
        epochs = apply_source_paper_csd(epochs)
        metadata = epochs.metadata.reset_index(drop=True)
        counts = {}
        networks = {}
        for condition in ("memory", "control"):
            idx = np.flatnonzero((metadata.condition == condition).to_numpy())
            counts[condition] = int(len(idx))
            if len(idx) < args.min_epochs:
                raise ValueError(
                    f"Block 1 {condition}: {len(idx)} valid epochs, below {args.min_epochs}"
                )
            networks[condition] = debiased_wpli2(
                epochs[idx].get_data(), raw.info["sfreq"], fmin=4.0, fmax=7.0
            )
            edge_values = networks[condition][np.triu_indices(args.n_channels, k=1)]
            finite_edges = edge_values[np.isfinite(edge_values)]
            edge_sd = float(np.std(finite_edges)) if finite_edges.size else float("nan")
            print(
                f"connectivity_qc {condition}: finite_upper_edges={finite_edges.size}, "
                f"upper_edge_sd={edge_sd}, "
                f"min={float(np.min(finite_edges)) if finite_edges.size else 'nan'}, "
                f"max={float(np.max(finite_edges)) if finite_edges.size else 'nan'}"
            )
            if finite_edges.size < 3 or not np.isfinite(edge_sd) or edge_sd == 0:
                raise ValueError(
                    f"{condition}: wPLI2 has no variable finite upper-triangle edge values"
                )
        args.out_dir.mkdir(parents=True, exist_ok=True)
        output = args.out_dir / f"{pid}_block-01_theta_wpli2_smoke.npz"
        np.savez_compressed(
            output,
            channels=np.asarray(channels, dtype=str),
            memory_wpli2=networks["memory"],
            passive_wpli2=networks["control"],
        )
        summary = {
            "participant_id": pid,
            "dataset_snapshot": snapshot,
            "block": 1,
            "channels": channels,
            "sampling_rate_hz": raw.info["sfreq"],
            "full_recording_montage_qc": montage_qc,
            "raw_reference_status_before_referencing": raw_reference_status,
            "bids_eeg_reference": eeg_sidecar.get("EEGReference"),
            "bids_eeg_ground": eeg_sidecar.get("EEGGround"),
            "power_line_frequency_hz": eeg_sidecar.get("PowerLineFrequency"),
            "channel_units_in_bids": sorted(channel_table.units.dropna().unique().tolist()),
            "event_sample_minus_onset_sfreq_samples_abs_max": float(timing_error_samples.abs().max()),
            "valid_epochs_by_condition": counts,
            "behavior_event_qc": behavior_qc,
            "connectivity": "MNE-Connectivity wpli2_debiased, multitaper, 4-7 Hz on CSD epochs",
            "source_preprocessing_parameters": source_preprocessing_parameters(),
            "output_file": output.name,
            "technical_smoke_only": True,
            "not_confirmatory": True,
            "limitations": [
                "eight-channel subset used only to validate software plumbing",
                "one block only; no block-stability estimate",
                "AMICA and manual component/residual-artifact decisions are not reproduced",
                "no full QC covariates",
            ],
        }
        (args.out_dir / "one_block_smoke_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    finally:
        if raw is not None:
            raw.close()
        run("datalad", "drop", *rel, cwd=root)


if __name__ == "__main__":
    main()
