#!/usr/bin/env python3
"""Run subject-grouped nested-CV model comparisons after QC is complete."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold

from cogsci_network_stability.modeling import (
    _nested_oof,
    bootstrap_delta_r2,
    paired_split_half_reliability,
    validate_confirmatory_feature_provenance,
)


BASELINE = ["theta_power_db", "bad_channel_count", "valid_epoch_count", "resting_signal_quality"]
MEMORY = "memory_network_stability_fisher_z"
PASSIVE = "passive_network_stability_fisher_z"
OUTCOME = "target_recall_rate"
GROUP = "participant_id"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--qc-table", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--cohort", choices=("primary9", "all65"), default="primary9", help="primary9: 64 full nine-block participants; all65: include sub-094 under its eight-block split rule.")
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20271223)
    parser.add_argument(
        "--allow-provisional-global-template", action="store_true",
        help="Run an explicitly exploratory model despite a full-cohort metadata channel template. Never use as confirmatory evidence.",
    )
    args = parser.parse_args()

    features = pd.read_csv(args.features)
    if args.allow_provisional_global_template:
        # The resulting report is explicitly marked exploratory below.
        pass
    else:
        validate_confirmatory_feature_provenance(features)
    qc = pd.read_csv(args.qc_table, sep="\t")
    required_qc = {GROUP, "bad_channel_count", "resting_signal_quality", "review_status"}
    if not required_qc.issubset(qc.columns):
        raise ValueError(f"QC table must include {sorted(required_qc)}")
    if qc[GROUP].duplicated().any():
        raise ValueError("QC table must contain at most one row per participant")

    # Always take manually reviewed QC values from the dedicated table, never
    # from provisional blank columns in the feature-extraction output.
    features = features.drop(
        columns=[c for c in ("bad_channel_count", "resting_signal_quality", "review_status") if c in features],
        errors="ignore",
    )
    frame = features.merge(
        qc[[GROUP, "bad_channel_count", "resting_signal_quality", "review_status"]],
        on=GROUP,
        how="left",
        validate="many_to_one",
    )
    if args.cohort == "primary9":
        frame = frame.loc[frame["n_blocks"] == 9].copy()
    # all65 deliberately retains the single eight-block participant alongside
    # the 64 nine-block participants. A one-person-only CV cohort is invalid.

    if frame.empty:
        raise ValueError("No rows in the selected cohort")
    incomplete_review = sorted(
        frame.loc[frame["review_status"].fillna("pending") != "complete", GROUP].astype(str).unique()
    )
    if incomplete_review:
        raise ValueError(
            "Confirmatory model blocked: manual signal QC is not complete for "
            + ", ".join(incomplete_review)
        )

    reliability = {
        "memory": paired_split_half_reliability(
            frame, MEMORY, n_boot=args.bootstrap_replicates, seed=args.seed
        ),
        "passive": paired_split_half_reliability(
            frame, PASSIVE, n_boot=args.bootstrap_replicates, seed=args.seed
        ),
    }

    models = {
        "baseline": BASELINE,
        "baseline_plus_memory": [*BASELINE, MEMORY],
        "baseline_plus_passive_negative_control": [*BASELINE, PASSIVE],
        "baseline_plus_passive_and_memory": [*BASELINE, PASSIVE, MEMORY],
    }
    columns = sorted({OUTCOME, GROUP, *[x for p in models.values() for x in p]})
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"Feature table missing columns: {missing}")
    missing_values = frame[columns].isna().sum()
    if (missing_values > 0).any():
        raise ValueError(
            "Confirmatory model blocked: missing values remain: "
            + json.dumps(missing_values[missing_values > 0].to_dict())
        )

    frame = frame.sort_values([GROUP, "split_scheme", "source_half"]).reset_index(drop=True)
    y = frame[OUTCOME].to_numpy(dtype=float)
    groups = frame[GROUP].astype(str).to_numpy()
    predictions: dict[str, np.ndarray] = {}
    scores: dict[str, float] = {}
    for name, predictors in models.items():
        pred = _nested_oof(
            frame,
            OUTCOME,
            predictors,
            GROUP,
            outer_folds=args.outer_folds,
            inner_folds=args.inner_folds,
        )
        predictions[name] = pred
        scores[name] = float(r2_score(y, pred))

    comparisons = {
        "memory_vs_baseline": "baseline_plus_memory",
        "passive_vs_baseline": "baseline_plus_passive_negative_control",
        "memory_increment_beyond_passive": "baseline_plus_passive_and_memory",
    }
    comparison_results = {}
    for label, model_name in comparisons.items():
        point, lower, upper = bootstrap_delta_r2(
            y,
            predictions["baseline"],
            predictions[model_name],
            groups,
            n_boot=args.bootstrap_replicates,
            seed=args.seed,
        )
        comparison_results[label] = {
            "delta_r2": point,
            "ci95": [lower, upper],
            "model_r2": scores[model_name],
            "baseline_r2": scores["baseline"],
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_frame = frame[[GROUP, "n_blocks", "split_scheme", "source_half", "target_half", OUTCOME]].copy()
    fold_ids = np.full(len(frame), -1, dtype=int)
    outer = GroupKFold(n_splits=args.outer_folds)
    for fold_id, (_train_idx, test_idx) in enumerate(outer.split(frame, y, groups), start=1):
        fold_ids[test_idx] = fold_id
    if np.any(fold_ids < 1):
        raise RuntimeError("Not every subject-level row received an outer fold")
    pred_frame["outer_fold"] = fold_ids
    for name, pred in predictions.items():
        pred_frame[f"prediction_{name}"] = pred
    pred_frame.to_csv(args.out_dir / "out_of_fold_predictions.csv", index=False)
    report = {
        "cohort": args.cohort,
        "n_participants": int(frame[GROUP].nunique()),
        "n_split_direction_rows": int(len(frame)),
        "outer_folds": args.outer_folds,
        "inner_folds": args.inner_folds,
        "bootstrap_replicates": args.bootstrap_replicates,
        "r2": scores,
        "comparisons": comparison_results,
        "split_half_reliability": reliability,
        "interpretation_gate": "Inspect memory and passive A/B reliability with participant-bootstrap intervals before interpreting predictive comparisons.",
        "confirmatory_template_gate_passed": not args.allow_provisional_global_template,
        "analysis_status": "exploratory_due_to_global_metadata_template" if args.allow_provisional_global_template else "training_fold_template_provenance_checked",
        "warning": "This script does not perform the preregistered power simulation or independently validate analysis thresholds. The --allow-provisional-global-template path is exploratory only.",
    }
    (args.out_dir / "model_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
