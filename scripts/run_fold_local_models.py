#!/usr/bin/env python3
"""Run the blueprint's fold-local, reciprocal-direction prediction and reliability.

This is deliberately fail-closed. A one-subject technical pilot can never be
used as a CV cohort. The CLI exposes exploratory mode only; there is no
confirmatory execution path while source preprocessing, manual artifact review,
QC definitions, and the minimum retained-epoch threshold remain unfrozen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cogsci_network_stability.fold_local_modeling import (
    bootstrap_reciprocal_direction_delta_r2,
    run_fold_local_nested_prediction,
    summarize_reciprocal_direction_delta_r2,
    summarize_split_half_reliability,
)

GROUP = "participant_id"
OUTCOME = "target_recall_rate"
BASELINE = (
    "theta_power_db",
    "bad_channel_count",
    "valid_epoch_count",
    "resting_signal_quality",
)
MEMORY = "memory_network_stability_fisher_z"
PASSIVE = "passive_network_stability_fisher_z"
KEY = [GROUP, "outer_fold_id", "split_scheme", "source_half", "target_half"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_fold_feature_tables(features_root: Path) -> tuple[dict[int, pd.DataFrame], dict]:
    manifest_path = features_root / "subject_major_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset_snapshot") != "1.0.6":
        raise ValueError("Feature manifest must be pinned to ds003838 snapshot 1.0.6")
    for field in ("dataset_git_commit", "analysis_git_commit"):
        value = str(manifest.get(field, ""))
        if len(value) != 40 or any(ch not in "0123456789abcdef" for ch in value):
            raise ValueError(f"Feature manifest has invalid {field}")
    fold_meta = {
        int(item["fold_id"]): item for item in manifest.get("folds", [])
    }
    if set(fold_meta) != set(range(1, 6)):
        raise ValueError("Feature manifest must contain exactly five fold records")
    fold_tables: dict[int, pd.DataFrame] = {}
    for fold_id, item in sorted(fold_meta.items()):
        feature_path = features_root / str(item["features_file"])
        spatial_path = features_root / str(item["spatial_template_file"])
        for path, checksum, label in (
            (feature_path, item.get("features_sha256"), "feature table"),
            (spatial_path, item.get("spatial_template_sha256"), "spatial template"),
        ):
            if not path.is_file():
                raise FileNotFoundError(path)
            if not checksum or sha256(path) != checksum:
                raise ValueError(f"Fold {fold_id}: {label} SHA-256 mismatch")
        if feature_path.name != "fold_features.csv":
            raise ValueError(f"Fold {fold_id}: unexpected feature filename {feature_path.name!r}")

        # Re-open the checksum-verified spatial template and verify its
        # provenance, channel order, and sensor-coordinate array. A matching
        # filename/hash alone is not evidence that it was fitted on train IDs.
        spatial = json.loads(spatial_path.read_text(encoding="utf-8"))
        train_ids = [str(x) for x in item.get("training_participants", [])]
        channels = [str(x) for x in item.get("channels", [])]
        if not train_ids or len(train_ids) != len(set(train_ids)):
            raise ValueError(f"Fold {fold_id}: invalid training participant list in manifest")
        if not channels or len(channels) != len(set(channels)):
            raise ValueError(f"Fold {fold_id}: invalid channel list in manifest")
        if spatial.get("training_participants") != train_ids:
            raise ValueError(f"Fold {fold_id}: spatial template training IDs differ from outer-train manifest")
        if spatial.get("channels") != channels:
            raise ValueError(f"Fold {fold_id}: spatial template channel order differs from manifest")
        positions = np.asarray(spatial.get("positions_mm"), dtype=float)
        if positions.shape != (len(channels), 3) or not np.isfinite(positions).all():
            raise ValueError(f"Fold {fold_id}: spatial template has invalid sensor coordinates")
        expected_edges = [[channels[i], channels[j]]
                          for i in range(len(channels))
                          for j in range(i + 1, len(channels))]
        if int(item.get("edge_count", -1)) != len(expected_edges):
            raise ValueError(f"Fold {fold_id}: manifest upper-triangle edge count is inconsistent")
        if item.get("edge_order") != expected_edges:
            raise ValueError(f"Fold {fold_id}: manifest edge order differs from named channel upper triangle")
        fold_tables[fold_id] = pd.read_csv(feature_path)
    return fold_tables, manifest


def validate_full_primary_cohort(
    fold_tables: dict[int, pd.DataFrame],
    manifest: dict,
    *,
    sensitivity: bool = False,
) -> list[str]:
    """Validate either the 64-person primary or the separate 65-person sensitivity cohort."""
    cohort = [str(x) for x in manifest.get("template_cohort_participant_ids", [])]
    processed = [str(x) for x in manifest.get("processed_participant_ids", [])]
    expected_n = 65 if sensitivity else 64
    if len(cohort) != expected_n or len(set(cohort)) != expected_n:
        description = "65-person sensitivity" if sensitivity else "64-person primary"
        raise ValueError(f"{description} cohort must contain exactly {expected_n} unique participants")
    if sensitivity and "sub-094" not in cohort:
        raise ValueError("Sensitivity cohort must include sub-094 as its eight-block participant")
    if not sensitivity and "sub-094" in cohort:
        raise ValueError("sub-094 must remain outside the 64-person primary cohort")
    if set(processed) != set(cohort) or len(processed) != expected_n:
        raise ValueError(f"All {expected_n} participants in the selected cohort must have signal features before CV")
    manifest_folds = {
        int(item["fold_id"]): item
        for item in manifest.get("folds", [])
    }
    if set(manifest_folds) != set(range(1, 6)):
        raise ValueError("Manifest must contain exactly five outer-fold partitions")
    heldout_seen: list[str] = []
    for fold_id, frame in sorted(fold_tables.items()):
        required = {
            GROUP, "outer_fold_id", "outer_role", "n_blocks", "split_scheme",
            "source_half", "target_half", OUTCOME, MEMORY, PASSIVE, *BASELINE,
            "channel_template_scope", "spatial_template_scope",
            "channel_template_channels",
            "memory_available_epoch_count", "passive_available_epoch_count",
            "network_epochs_used_memory", "network_epochs_used_passive",
            "balanced_epochs_per_block_condition",
        }
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Fold {fold_id} missing columns: {sorted(missing)}")
        if frame["outer_fold_id"].nunique() != 1 or int(frame["outer_fold_id"].iloc[0]) != fold_id:
            raise ValueError(f"Fold {fold_id}: inconsistent outer_fold_id")
        if set(frame[GROUP].astype(str)) != set(cohort):
            raise ValueError(
                f"Fold {fold_id}: feature table does not cover all {expected_n} participants"
            )
        numeric = [
            "n_blocks", OUTCOME, MEMORY, PASSIVE, *BASELINE,
            "memory_available_epoch_count", "passive_available_epoch_count",
            "network_epochs_used_memory", "network_epochs_used_passive",
            "balanced_epochs_per_block_condition",
        ]
        numeric_values = frame[numeric].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(numeric_values).all():
            raise ValueError(f"Fold {fold_id}: required numeric features contain NaN or infinity")
        if not (frame["channel_template_scope"] == "outer_training_fold_channel_intersection").all():
            raise ValueError(f"Fold {fold_id}: channel template was not fitted within outer training participants")
        if not (frame["spatial_template_scope"] == "outer_training_fold_median_electrode_coordinates").all():
            raise ValueError(f"Fold {fold_id}: spatial template was not fitted within outer training participants")
        expected_channel_string = ",".join(
            str(x) for x in manifest_folds[fold_id].get("channels", [])
        )
        if not expected_channel_string or not (
            frame["channel_template_channels"].astype(str) == expected_channel_string
        ).all():
            raise ValueError(f"Fold {fold_id}: feature rows do not preserve the manifest channel order")
        expected_rows = {
            ("odd_even", "A", "B"), ("odd_even", "B", "A"),
            ("front_back", "A", "B"), ("front_back", "B", "A"),
        }
        for participant, part in frame.groupby(GROUP):
            rows = set(zip(
                part["split_scheme"].astype(str),
                part["source_half"].astype(str),
                part["target_half"].astype(str),
            ))
            if rows != expected_rows or len(part) != 4:
                raise ValueError(
                    f"Fold {fold_id}, {participant}: expected four reciprocal split rows"
                )
            expected_block_count = 8 if sensitivity and str(participant) == "sub-094" else 9
            if set(part["n_blocks"].astype(int)) != {expected_block_count}:
                raise ValueError(
                    f"Participant {participant} must have {expected_block_count} complete blocks "
                    f"for the selected {'sensitivity' if sensitivity else 'primary'} cohort"
                )
            for row in part.itertuples(index=False):
                n_blocks = int(row.n_blocks)
                if row.split_scheme == "odd_even":
                    n_source_blocks = 5 if n_blocks == 9 and row.source_half == "A" else 4
                elif row.split_scheme == "front_back":
                    n_source_blocks = 4
                else:
                    raise ValueError(
                        f"Fold {fold_id}, {participant}: unknown split scheme {row.split_scheme!r}"
                    )
                expected_used = (
                    int(n_source_blocks) * int(row.balanced_epochs_per_block_condition)
                )
                if (
                    int(row.network_epochs_used_memory) != expected_used
                    or int(row.network_epochs_used_passive) != expected_used
                ):
                    raise ValueError(
                        f"Fold {fold_id}, {participant}: network-used epoch count does not "
                        "match the fixed per-block/per-condition draw"
                    )
                if (
                    int(row.valid_epoch_count)
                    != int(row.memory_available_epoch_count) + int(row.passive_available_epoch_count)
                    or int(row.memory_available_epoch_count) < int(row.network_epochs_used_memory)
                    or int(row.passive_available_epoch_count) < int(row.network_epochs_used_passive)
                ):
                    raise ValueError(
                        f"Fold {fold_id}, {participant}: valid_epoch_count must equal the "
                        "pre-subsampling memory+passive available counts and exceed network use"
                    )
        fold_meta = manifest_folds[fold_id]
        expected_train = set(str(x) for x in fold_meta.get("training_participants", []))
        expected_test = set(str(x) for x in fold_meta.get("heldout_participants", []))
        if expected_train & expected_test or expected_train | expected_test != set(cohort):
            raise ValueError(f"Fold {fold_id}: manifest train/test partition is invalid")
        observed_roles = frame.groupby(GROUP)["outer_role"].agg(
            lambda values: set(values.astype(str))
        ).to_dict()
        for participant in cohort:
            expected_role = "heldout" if participant in expected_test else "training"
            if observed_roles.get(participant) != {expected_role}:
                raise ValueError(
                    f"Fold {fold_id}: role for {participant} does not match manifest partition"
                )
        test_ids = expected_test
        train_ids = expected_train
        if test_ids & train_ids or test_ids | train_ids != set(cohort) or len(test_ids) == 0:
            raise ValueError(f"Fold {fold_id}: invalid training/held-out partition")
        heldout_seen.extend(sorted(test_ids))
    if sorted(heldout_seen) != sorted(cohort) or len(heldout_seen) != expected_n:
        raise ValueError("Each participant in the selected cohort must be held out exactly once")
    return sorted(cohort)


def attach_qc(
    fold_tables: dict[int, pd.DataFrame],
    qc_path: Path | None,
    *,
    allow_candidate_qc: bool,
) -> tuple[dict[int, pd.DataFrame], str]:
    if qc_path is None:
        if not allow_candidate_qc:
            raise ValueError(
                "A participant-level reviewed QC table is required. "
                "For a labelled exploratory run only, use --allow-candidate-qc."
            )
        qc_source = "task-rest PyPREP candidates already present in extraction tables; not manually reviewed"
        return fold_tables, qc_source

    sep = "\t" if qc_path.suffix.lower() in {".tsv", ".txt"} else ","
    qc = pd.read_csv(qc_path, sep=sep)
    required = {GROUP, "bad_channel_count", "resting_signal_quality", "review_status"}
    missing = required.difference(qc.columns)
    if missing:
        raise ValueError(f"QC table missing columns: {sorted(missing)}")
    if qc[GROUP].astype(str).duplicated().any():
        raise ValueError("QC table must have exactly one row per participant")
    expected_ids = set(fold_tables[min(fold_tables)][GROUP].astype(str))
    observed_ids = set(qc[GROUP].astype(str))
    if observed_ids != expected_ids:
        raise ValueError("QC table participant IDs must exactly match the selected analysis cohort")
    qc_values = qc[["bad_channel_count", "resting_signal_quality"]].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=float)
    if not np.isfinite(qc_values).all():
        raise ValueError("Reviewed QC table contains missing or non-finite covariates")
    if set(qc.review_status.astype(str)) != {"complete"}:
        pending = sorted(qc.loc[qc.review_status.astype(str) != "complete", GROUP].astype(str).unique())
        raise ValueError(f"Manual QC review is not complete for: {pending}")
    result = {}
    for fold_id, frame in fold_tables.items():
        frame = frame.drop(
            columns=["bad_channel_count", "resting_signal_quality", "review_status"],
            errors="ignore",
        )
        merged = frame.merge(
            qc[[GROUP, "bad_channel_count", "resting_signal_quality", "review_status"]],
            on=GROUP, how="left", validate="many_to_one",
        )
        if merged[["bad_channel_count", "resting_signal_quality"]].isna().any().any():
            raise ValueError(f"Fold {fold_id}: reviewed QC table does not cover all participants")
        result[fold_id] = merged
    return result, "participant-level reviewed QC table"


def _comparison(
    predictions: pd.DataFrame,
    *,
    augmented_name: str,
    n_boot: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    generic = predictions[KEY + [
        OUTCOME, "prediction_baseline",
        f"prediction_{augmented_name}",
    ]].rename(columns={f"prediction_{augmented_name}": "prediction_augmented"})
    summary = summarize_reciprocal_direction_delta_r2(generic)
    interval = bootstrap_reciprocal_direction_delta_r2(
        generic, n_boot=n_boot, seed=seed
    )
    return summary, interval


def run_models(
    features_root: Path,
    out_dir: Path,
    *,
    qc_path: Path | None,
    exploratory: bool,
    allow_candidate_qc: bool,
    n_boot: int,
    seed: int,
    sensitivity: bool = False,
) -> dict:
    if not exploratory:
        raise RuntimeError(
            "Confirmatory execution is disabled. The preprocessing, manual artifact "
            "review, QC definitions, and minimum retained-epoch threshold are not frozen."
        )
    cohort_type = (
        "65_person_sensitivity_including_sub094" if sensitivity
        else "64_person_primary_nine_block"
    )
    existing_manifest = out_dir / "model_run_manifest.json"
    if existing_manifest.is_file():
        previous = json.loads(existing_manifest.read_text(encoding="utf-8"))
        if previous.get("cohort_type") != cohort_type:
            raise ValueError(
                "Refusing to overwrite model outputs from a different cohort type; "
                "use separate primary and sensitivity output directories"
            )
    if n_boot < 2000:
        raise ValueError("The blueprint requires at least 2,000 participant bootstrap replicates")
    fold_tables, manifest = load_fold_feature_tables(features_root)
    participants = validate_full_primary_cohort(
        fold_tables, manifest, sensitivity=sensitivity
    )
    fold_tables, qc_source = attach_qc(
        fold_tables, qc_path, allow_candidate_qc=allow_candidate_qc
    )

    reliability = summarize_split_half_reliability(
        fold_tables, n_boot=n_boot, seed=seed
    )
    model_tables: dict[str, pd.DataFrame] = {}
    passive_baseline = (*BASELINE, PASSIVE)
    comparisons = {
        "memory_vs_qc_baseline": (BASELINE, (*BASELINE, MEMORY)),
        "passive_negative_control_vs_qc_baseline": (BASELINE, (*BASELINE, PASSIVE)),
        # The memory-specific contrast must compare QC+passive against
        # QC+passive+memory. Comparing QC alone against both predictors would
        # not isolate the incremental memory contribution.
        "memory_beyond_passive_control": (
            passive_baseline, (*BASELINE, PASSIVE, MEMORY)
        ),
    }
    for label, (baseline_predictors, augmented_predictors) in comparisons.items():
        model_tables[label] = run_fold_local_nested_prediction(
            fold_tables,
            outcome=OUTCOME,
            baseline_predictors=baseline_predictors,
            augmented_predictors=augmented_predictors,
            inner_folds=4,
        )

    base = model_tables["memory_vs_qc_baseline"]
    for comparison_name, candidate in model_tables.items():
        if not base[KEY].equals(candidate[KEY]):
            raise RuntimeError(f"{comparison_name}: held-out test rows differ from the primary comparison")
        if not (candidate["outer_role"].astype(str) == "heldout").all():
            raise RuntimeError(f"{comparison_name}: model output contains non-heldout rows")
        if not np.allclose(
            base[OUTCOME].to_numpy(dtype=float),
            candidate[OUTCOME].to_numpy(dtype=float),
            rtol=0.0, atol=1e-12,
        ):
            raise RuntimeError(f"{comparison_name}: held-out truth values differ")
        if comparison_name in {
            "memory_vs_qc_baseline",
            "passive_negative_control_vs_qc_baseline",
        } and not np.allclose(
            base["prediction_baseline"].to_numpy(dtype=float),
            candidate["prediction_baseline"].to_numpy(dtype=float),
            rtol=0.0, atol=1e-12,
        ):
            raise RuntimeError(
                f"{comparison_name}: shared QC-baseline predictions differ; comparisons are not paired"
            )
    merged = base[KEY + [
        "outer_role", "prediction_direction", OUTCOME,
        "prediction_baseline", "prediction_augmented",
        "alpha_baseline", "alpha_augmented", "baseline_error", "augmented_error",
    ]].rename(columns={
        "prediction_augmented": "prediction_memory",
        "alpha_augmented": "alpha_memory",
        "augmented_error": "memory_model_error",
    })
    passive_part = model_tables["passive_negative_control_vs_qc_baseline"][
        KEY + ["prediction_augmented", "alpha_augmented", "augmented_error"]
    ].rename(columns={
        "prediction_augmented": "prediction_passive",
        "alpha_augmented": "alpha_passive",
        "augmented_error": "passive_model_error",
    })
    merged = merged.merge(passive_part, on=KEY, how="inner", validate="one_to_one")

    # Retain the distinct QC+passive baseline prediction for the
    # memory-beyond-passive contrast. It is not the same model as QC alone.
    memory_specific = model_tables["memory_beyond_passive_control"][
        KEY + [
            "prediction_baseline", "alpha_baseline", "baseline_error",
            "prediction_augmented", "alpha_augmented", "augmented_error",
        ]
    ].rename(columns={
        "prediction_baseline": "prediction_passive_baseline",
        "alpha_baseline": "alpha_passive_baseline",
        "baseline_error": "passive_baseline_error",
        "prediction_augmented": "prediction_memory_plus_passive",
        "alpha_augmented": "alpha_memory_plus_passive",
        "augmented_error": "memory_plus_passive_model_error",
    })
    merged = merged.merge(memory_specific, on=KEY, how="inner", validate="one_to_one")
    if len(merged) != len(participants) * 4:
        raise RuntimeError(
            f"Held-out prediction table does not contain {len(participants)} participants x four reciprocal split rows"
        )
    expected_direction = (
        merged["source_half"].astype(str) + "->" +
        merged["target_half"].astype(str)
    )
    if not (merged["prediction_direction"].astype(str) == expected_direction).all():
        raise RuntimeError("Exported prediction_direction disagrees with reciprocal half labels")
    if set(merged["outer_role"].astype(str)) != {"heldout"}:
        raise RuntimeError("Prediction output must contain held-out participants only")

    comparison_specs = (
        (
            "memory_vs_qc_baseline",
            "prediction_baseline",
            "prediction_memory",
            list(BASELINE),
            [*BASELINE, MEMORY],
        ),
        (
            "passive_negative_control_vs_qc_baseline",
            "prediction_baseline",
            "prediction_passive",
            list(BASELINE),
            [*BASELINE, PASSIVE],
        ),
        (
            "memory_beyond_passive_control",
            "prediction_passive_baseline",
            "prediction_memory_plus_passive",
            [*BASELINE, PASSIVE],
            [*BASELINE, PASSIVE, MEMORY],
        ),
    )
    comparison_outputs = {}
    for i, (label, baseline_column, augmented_column,
            baseline_predictors, augmented_predictors) in enumerate(comparison_specs):
        generic = merged[KEY + [
            OUTCOME, baseline_column, augmented_column
        ]].rename(columns={
            baseline_column: "prediction_baseline",
            augmented_column: "prediction_augmented",
        })
        point = summarize_reciprocal_direction_delta_r2(generic)
        interval = bootstrap_reciprocal_direction_delta_r2(
            generic, n_boot=n_boot, seed=seed + i
        )
        comparison_outputs[label] = {
            "baseline_predictors": baseline_predictors,
            "augmented_predictors": augmented_predictors,
            "point_estimates": point.to_dict(orient="records"),
            "participant_bootstrap_95ci": interval.to_dict(orient="records"),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    reliability.to_csv(out_dir / "split_half_reliability.csv", index=False)
    merged.to_csv(out_dir / "out_of_fold_predictions.csv", index=False)
    (out_dir / "comparison_report.json").write_text(
        json.dumps(comparison_outputs, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report = {
        "dataset_snapshot": manifest["dataset_snapshot"],
        "analysis_git_commit": manifest.get("analysis_git_commit"),
        "n_participants": len(participants),
        "cohort_type": cohort_type,
        "sensitivity_cohort": bool(sensitivity),
        "n_split_direction_rows": len(merged),
        "n_outer_folds": len(fold_tables),
        "n_bootstrap": n_boot,
        "seed": seed,
        "qc_source": qc_source,
        "split_half_reliability_rows": len(reliability),
        "confirmatory": False,
        "analysis_status": "exploratory_provisional_preprocessing_or_qc",
        "feature_manifest_sha256": sha256(features_root / "subject_major_manifest.json"),
        "qc_table_sha256": sha256(qc_path) if qc_path is not None else None,
        "interpretation_order": "report memory/passive split-half reliability before interpreting any held-out predictive Delta R2",
        "comparisons": comparison_outputs,
        "same_heldout_rows_across_comparisons": True,
        "same_qc_baseline_predictions_for_memory_and_passive_negative_control": True,
        "memory_beyond_passive_uses_qc_plus_passive_as_its_baseline": True,
        "no_edge_selection": True,
    }
    (out_dir / "model_run_manifest.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--qc-table", type=Path, default=None)
    parser.add_argument("--exploratory", action="store_true")
    parser.add_argument("--allow-candidate-qc", action="store_true")
    parser.add_argument(
        "--sensitivity-cohort", action="store_true",
        help="Run the separate 65-person sensitivity cohort; requires sub-094 with exactly eight blocks.",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20271223)
    args = parser.parse_args()
    if args.bootstrap_replicates < 2000:
        parser.error("The blueprint requires at least 2,000 participant bootstrap replicates.")
    if not args.exploratory:
        parser.error(
            "The confirmatory runner is intentionally locked until source preprocessing, "
            "manual artifact review, QC definitions, and the minimum epoch threshold are frozen. "
            "Use --exploratory only for clearly labelled development analysis."
        )
    report = run_models(
        args.features_root,
        args.out_dir,
        qc_path=args.qc_table,
        exploratory=True,
        allow_candidate_qc=args.allow_candidate_qc,
        n_boot=args.bootstrap_replicates,
        seed=args.seed,
        sensitivity=args.sensitivity_cohort,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
