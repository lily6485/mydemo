#!/usr/bin/env python3
"""PURSUE selected-subject, multi-seed ICA stability audit 20.

This is a diagnostic rerun only. It exports matched component-map correlations,
iteration counts and provenance; it never removes components or uploads raw EEG.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.optimize import linear_sum_assignment

from scripts.run_pursue_eeg_preprocessing import INDEX_URL, SOURCE_COMMIT, canonical_channel, download
from scripts.run_pursue_ica_export import SEED, process_subject, safe_id

HIGH_CONDITION = ["sub-1091", "sub-3062", "sub-3058", "sub-3060", "sub-3067"]
LOW_CONDITION = ["sub-2110", "sub-1096", "sub-2073", "sub-3006", "sub-1050"]
SUBJECTS = HIGH_CONDITION + LOW_CONDITION
SEEDS = [20270101, 20270102, 20270103]
# Exact 27-channel participant-specific montage used by the original full-cohort
# ICA export (excluding TP9/TP10 mastoid reference electrodes).
FULL_SCALP_27 = [
    "FP1", "F3", "F7", "FC3", "C3", "C5", "P3", "P7", "PO7", "PO3",
    "O1", "Oz", "Pz", "CPz", "FP2", "Fz", "F4", "F8", "FC4", "Cz",
    "C4", "C6", "P4", "P8", "PO8", "PO4", "O2",
]


def classify_full_montage_channels(raw, channels_tsv: Path):
    """Select the original participant-specific 27-channel scalp montage."""
    channel_meta = pd.read_csv(channels_tsv, sep="\t", dtype=str).fillna("")
    label_col = "name" if "name" in channel_meta.columns else "label"
    labels = channel_meta[label_col].astype(str).tolist()
    raw_by_key = {}
    for channel in raw.ch_names:
        key = canonical_channel(channel)
        if key in raw_by_key:
            raise ValueError(f"Duplicate raw channel identity: {key}")
        raw_by_key[key] = channel
    bids_to_raw = {}
    missing_bids = []
    for label in labels:
        key = canonical_channel(label)
        if key not in raw_by_key:
            missing_bids.append(label)
        else:
            bids_to_raw[label] = raw_by_key[key]
    if missing_bids:
        raise ValueError(f"BIDS channels absent from raw header: {missing_bids}")
    eog_labels = {
        label for label in labels
        if canonical_channel(label) in {"heogl", "heogr", "veogl"}
    }
    eeg_labels = [label for label in labels if label not in eog_labels]
    if len(eeg_labels) != 29 or len(eog_labels) != 3:
        raise ValueError(f"Expected 29 EEG and 3 EOG labels, got {len(eeg_labels)} and {len(eog_labels)}")
    eeg_by_key = {canonical_channel(label): bids_to_raw[label] for label in eeg_labels}
    missing_scalp = [name for name in FULL_SCALP_27 if canonical_channel(name) not in eeg_by_key]
    if missing_scalp:
        raise ValueError(f"Selected subject lacks original 27-channel montage: {missing_scalp}")
    scalp = [eeg_by_key[canonical_channel(name)] for name in FULL_SCALP_27]
    eog_by_key = {canonical_channel(label): bids_to_raw[label] for label in eog_labels}
    mapping = {
        "HEOG_L": eog_by_key["heogl"], "HEOG_R": eog_by_key["heogr"],
        "VEOG_L": eog_by_key["veogl"], "TP9": eeg_by_key["tp9"],
        "TP10": eeg_by_key["tp10"], "FP2": eeg_by_key["fp2"],
    }
    return scalp, [bids_to_raw[label] for label in sorted(eog_labels)], mapping, []


def event_complete(session, store):
    event_rel = str(store["path"]).replace("_eeg.set", "_events.tsv")
    with tempfile.TemporaryDirectory(prefix="pursue_ica_stability_events_") as tmp:
        event_path = Path(tmp) / Path(event_rel).name
        download(session, event_rel, event_path)
        from scripts.audit_bids_events import summarize_events
        _, _, _, rows = summarize_events(event_path, "pursue")
        frame = pd.DataFrame(rows)
        frame = frame.loc[~frame["candidate_initial_segment_event"].astype(bool)]
        counts = frame.groupby("candidate_block_index_from_digit1_runs").size()
        return len(frame) == 200 and len(counts) == 5 and np.all(counts.to_numpy() == 40)


def validate_component_maps(maps, channels, expected_rank, subject, seed):
    maps = np.asarray(maps, dtype=float)
    if maps.ndim != 2 or maps.shape != (len(channels), int(expected_rank)):
        raise ValueError(
            f"{subject} seed {seed}: component-map shape {maps.shape} "
            f"does not match ({len(channels)}, {expected_rank})"
        )
    if len(channels) != len(set(channels)):
        raise ValueError(f"{subject} seed {seed}: duplicate channel names")
    if not np.isfinite(maps).all():
        raise ValueError(f"{subject} seed {seed}: non-finite component maps")
    if np.any(np.linalg.norm(maps, axis=0) <= 1e-15):
        raise ValueError(f"{subject} seed {seed}: zero-norm component map")
    return maps


def map_correlations(a, b):
    # Component maps are columns; channel order must match exactly.
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[0]:
        raise ValueError("Component-map arrays must be 2-D with equal channel counts")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Component maps must be finite")
    aa = a - a.mean(axis=0, keepdims=True)
    bb = b - b.mean(axis=0, keepdims=True)
    norm_a = np.linalg.norm(aa, axis=0, keepdims=True)
    norm_b = np.linalg.norm(bb, axis=0, keepdims=True)
    if np.any(norm_a <= 1e-15) or np.any(norm_b <= 1e-15):
        raise ValueError("Component maps must vary across channels after centering")
    aa /= norm_a
    bb /= norm_b
    return aa.T @ bb


def montage_channel_rename_map(channels, montage_names):
    """Match channel labels to standard-montage spelling without changing order."""
    lookup = {name.casefold(): name for name in montage_names}
    missing = [name for name in channels if name.casefold() not in lookup]
    if missing:
        raise ValueError(f"Channels absent from standard montage: {missing}")
    return {name: lookup[name.casefold()] for name in channels
            if name != lookup[name.casefold()]}


def matched_component_rows(subject, reference_seed, comparison_seed, corr):
    """Return one audit row per Hungarian-matched component pair."""
    corr = np.asarray(corr, dtype=float)
    if corr.ndim != 2 or not np.isfinite(corr).all():
        raise ValueError("Correlation matrix must be finite and 2-D")
    rows, cols = linear_sum_assignment(-np.abs(corr))
    return [
        {
            "subject": subject,
            "reference_seed": int(reference_seed),
            "comparison_seed": int(comparison_seed),
            "reference_component_index_0based": int(i),
            "comparison_component_index_0based": int(j),
            "signed_spatial_correlation": float(corr[i, j]),
            "absolute_spatial_correlation": float(abs(corr[i, j])),
        }
        for i, j in zip(rows, cols)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-iter", type=int, default=500)
    args = parser.parse_args()
    if args.max_iter < 1:
        parser.error("--max-iter must be a positive integer")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "CogSci2027-PURSUE-ICA-stability-20/1.0"})
    index = session.get(INDEX_URL, timeout=(20, 120)).json()
    if index.get("source_commit") != SOURCE_COMMIT:
        raise ValueError("Unexpected PURSUE source commit")
    stores = {str(x["path"]).split("/")[0]: x for x in index.get("stores", [])}
    missing = sorted(set(SUBJECTS) - set(stores))
    if missing:
        raise ValueError(f"Stability whitelist subjects absent from source index: {missing}")

    results = []
    with tempfile.TemporaryDirectory(prefix="pursue_ica_stability_") as tmp:
        root = Path(tmp)
        for subject in SUBJECTS:
            store = stores[subject]
            if not event_complete(session, store):
                raise ValueError(f"{subject}: complete 5x40 sequence audit failed")
            for seed in SEEDS:
                out = root / str(seed)
                out.mkdir(parents=True, exist_ok=True)
                row = process_subject(session, store, out, seed=seed, channel_classifier=classify_full_montage_channels, max_iter=args.max_iter)
                manifest_path = out / safe_id(subject) / f"{subject}_ica_manifest.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if row.get("status") != "PASS":
                    raise ValueError(f"{subject} seed {seed}: ICA export status is not PASS")
                with np.load(out / safe_id(subject) / f"{subject}_ica_decomposition.npz") as z:
                    maps = z["component_maps"].copy()
                    channels = z["channel_names"].astype(str).tolist()
                maps = validate_component_maps(
                    maps, channels, row["estimated_rank"], subject, seed
                )
                if int(row["n_components"]) != maps.shape[1]:
                    raise ValueError(f"{subject} seed {seed}: component count mismatch")
                results.append({
                    "subject": subject, "seed": seed, "status": row["status"],
                    "n_channels": row["n_ica_channels"], "rank": row["estimated_rank"],
                    "n_components": row["n_components"], "n_iter": manifest["n_iter"],
                    "fit_reached_max_iter": manifest["fit_reached_max_iter"],
                    "montage_source": manifest["montage_source"],
                    "decomposition_sha256": manifest["decomposition_sha256"],
                    "component_maps_sha256": hashlib.sha256(np.ascontiguousarray(maps).tobytes()).hexdigest(),
                    "channels": channels, "maps": maps,
                })

        matches = []
        component_matches = []
        for subject in SUBJECTS:
            subject_runs = [x for x in results if x["subject"] == subject]
            ref = next(x for x in subject_runs if x["seed"] == SEEDS[0])
            for run in subject_runs:
                if run["seed"] == SEEDS[0]:
                    continue
                if run["channels"] != ref["channels"] or run["rank"] != ref["rank"]:
                    raise ValueError(f"{subject}: channel/rank mismatch across seeds")
                corr = map_correlations(ref["maps"], run["maps"])
                matched_rows = matched_component_rows(
                    subject, SEEDS[0], run["seed"], corr
                )
                component_matches.extend(matched_rows)
                vals = np.asarray([
                    row["absolute_spatial_correlation"] for row in matched_rows
                ], dtype=float)
                matches.append({
                    "subject": subject, "reference_seed": SEEDS[0], "comparison_seed": run["seed"],
                    "n_matched_components": len(vals),
                    "mean_abs_map_correlation": float(np.mean(vals)),
                    "median_abs_map_correlation": float(np.median(vals)),
                    "min_abs_map_correlation": float(np.min(vals)),
                    "fraction_ge_0_90": float(np.mean(vals >= .90)),
                    "fraction_ge_0_80": float(np.mean(vals >= .80)),
                    "max_iter_reached": bool(ref["fit_reached_max_iter"] or run["fit_reached_max_iter"]),
                })
        # Export a blinded spatial-map review sheet for low-correlation pairs.
        # This is not an artifact classifier and does not include AI triage labels.
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
        import mne

        low_rows = [
            row for row in component_matches
            if row["absolute_spatial_correlation"] < 0.80
        ]
        low_rows = sorted(
            low_rows,
            key=lambda row: (row["absolute_spatial_correlation"], row["subject"],
                             row["reference_seed"], row["comparison_seed"])
        )
        low_tsv = args.output_dir / "pursue_ica_stability_low_map_matches_20.tsv"
        pd.DataFrame(low_rows).to_csv(low_tsv, sep="\t", index=False)
        pdf_path = args.output_dir / "pursue_ica_stability_low_map_topographies_20.pdf"
        with PdfPages(pdf_path) as pdf:
            for row in low_rows:
                subject_runs = [x for x in results if x["subject"] == row["subject"]]
                ref_run = next(x for x in subject_runs if x["seed"] == row["reference_seed"])
                cmp_run = next(x for x in subject_runs if x["seed"] == row["comparison_seed"])
                ref_idx = row["reference_component_index_0based"]
                cmp_idx = row["comparison_component_index_0based"]
                info = mne.create_info(ref_run["channels"], sfreq=500.0, ch_types="eeg")
                montage = mne.channels.make_standard_montage("standard_1020")
                rename_map = montage_channel_rename_map(ref_run["channels"], montage.ch_names)
                if rename_map:
                    info.rename_channels(rename_map)
                info.set_montage(montage, on_missing="raise")
                fig, axes = plt.subplots(1, 2, figsize=(10, 5))
                mne.viz.plot_topomap(
                    ref_run["maps"][:, ref_idx], info, axes=axes[0],
                    show=False, contours=6, sensors=True,
                )
                mne.viz.plot_topomap(
                    cmp_run["maps"][:, cmp_idx], info, axes=axes[1],
                    show=False, contours=6, sensors=True,
                )
                corr_value = row["absolute_spatial_correlation"]
                fig.suptitle(
                    f'{row["subject"]}: |r|={corr_value:.4f} '
                    f'(reference seed {row["reference_seed"]}, component {ref_idx}; '
                    f'comparison seed {row["comparison_seed"]}, component {cmp_idx})\n'
                    "Spatial maps only — not artifact/neural labels; approximate standard_1020 positions",
                    fontsize=10,
                )
                axes[0].set_title("Reference fit")
                axes[1].set_title("Comparison fit")
                fig.tight_layout(rect=(0, 0, 1, 0.88))
                pdf.savefig(fig)
                plt.close(fig)

        fit_rows = [{
            k: v for k, v in x.items() if k not in {"channels", "maps"}
        } for x in results]
        pd.DataFrame(fit_rows).to_csv(args.output_dir / "pursue_ica_stability_fit_qc_20.tsv",
                                      sep="\t", index=False)
        pd.DataFrame(matches).to_csv(args.output_dir / "pursue_ica_stability_map_matching_20.tsv",
                                     sep="\t", index=False)
        pd.DataFrame(component_matches).to_csv(
            args.output_dir / "pursue_ica_stability_component_matches_20.tsv",
            sep="\t", index=False,
        )
        report = {
            "experiment_name": f"PURSUE selected-subject multi-seed ICA stability audit {args.max_iter}-iteration sensitivity 20",
            "max_iter": int(args.max_iter),
            "status": "PASS" if len(results) == len(SUBJECTS) * len(SEEDS) else "FAIL",
            "subjects": SUBJECTS, "high_condition_group": HIGH_CONDITION,
            "low_condition_comparison_group": LOW_CONDITION, "seeds": SEEDS,
            "n_subjects": len(SUBJECTS), "n_fits": len(results),
            "n_map_comparisons": len(matches),
            "montage": "participant-specific original 27-channel scalp montage; exact original full-cohort export channel order",
            "matching": "Hungarian assignment maximizing absolute spatial map correlation; sign-invariant",
            "fit_diagnostics": "MNE n_iter recorded; reaching max_iter is a review flag, not proof of non-convergence",
            "raw_or_trial_level_eeg_uploaded": False,
            "automatic_component_exclusion": False,
            "interpretation": "Exploratory decomposition stability diagnostic only; not component identity proof, artifact adjudication, or neural mechanism evidence.",
            "human_review_gate": "OPEN",
        }
        (args.output_dir / "pursue_ica_stability_report_20.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
