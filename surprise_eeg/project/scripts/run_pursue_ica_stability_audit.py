#!/usr/bin/env python3
"""PURSUE selected-subject, multi-seed ICA stability audit 20.

This is a diagnostic rerun only. It exports matched component-map correlations,
iteration counts and provenance; it never removes components or uploads raw EEG.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.optimize import linear_sum_assignment

from scripts.run_pursue_eeg_preprocessing import INDEX_URL, SOURCE_COMMIT, download
from scripts.run_pursue_ica_export import SEED, process_subject, safe_id

HIGH_CONDITION = ["sub-1091", "sub-3062", "sub-3058", "sub-3060", "sub-3067"]
LOW_CONDITION = ["sub-2110", "sub-1096", "sub-2073", "sub-3006", "sub-1050"]
SUBJECTS = HIGH_CONDITION + LOW_CONDITION
SEEDS = [20270101, 20270102, 20270103]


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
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
                row = process_subject(session, store, out, seed=seed)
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
                    "channels": channels, "maps": maps,
                })

        matches = []
        for subject in SUBJECTS:
            subject_runs = [x for x in results if x["subject"] == subject]
            ref = next(x for x in subject_runs if x["seed"] == SEEDS[0])
            for run in subject_runs:
                if run["seed"] == SEEDS[0]:
                    continue
                if run["channels"] != ref["channels"] or run["rank"] != ref["rank"]:
                    raise ValueError(f"{subject}: channel/rank mismatch across seeds")
                corr = map_correlations(ref["maps"], run["maps"])
                rows, cols = linear_sum_assignment(-np.abs(corr))
                vals = np.abs(corr[rows, cols])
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
        fit_rows = [{
            k: v for k, v in x.items() if k not in {"channels", "maps"}
        } for x in results]
        pd.DataFrame(fit_rows).to_csv(args.output_dir / "pursue_ica_stability_fit_qc_20.tsv",
                                      sep="\t", index=False)
        pd.DataFrame(matches).to_csv(args.output_dir / "pursue_ica_stability_map_matching_20.tsv",
                                     sep="\t", index=False)
        report = {
            "experiment_name": "PURSUE selected-subject multi-seed ICA stability audit 20",
            "status": "PASS" if len(results) == len(SUBJECTS) * len(SEEDS) else "FAIL",
            "subjects": SUBJECTS, "high_condition_group": HIGH_CONDITION,
            "low_condition_comparison_group": LOW_CONDITION, "seeds": SEEDS,
            "n_subjects": len(SUBJECTS), "n_fits": len(results),
            "n_map_comparisons": len(matches),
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
