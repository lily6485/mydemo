#!/usr/bin/env python3
"""Fail-closed validation of the real-data subject-major technical pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_checksum(path: Path, expected: str | None, label: str) -> None:
    if not expected or _sha256(path) != expected:
        raise ValueError(f"{label}: missing or mismatched SHA-256 checksum")


def validate_pilot(output_dir: Path, *, expected_participant: str = "sub-032",
                   expected_folds: int = 5) -> dict[str, object]:
    manifest_path = output_dir / "subject_major_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset_snapshot") != "1.0.6":
        raise ValueError("Pilot is not pinned to OpenNeuro snapshot 1.0.6")
    if manifest.get("confirmatory_model_ready") is not False:
        raise ValueError("Technical pilot must remain explicitly non-confirmatory")
    if not re.fullmatch(r"[0-9a-f]{40}", str(manifest.get("dataset_git_commit", ""))):
        raise ValueError("Missing or invalid pinned dataset git commit")
    if not re.fullmatch(r"[0-9a-f]{40}", str(manifest.get("analysis_git_commit", ""))):
        raise ValueError("Missing or invalid analysis git commit")
    processed_ids = [str(x) for x in manifest.get("processed_participant_ids", [])]
    cohort_ids = [str(x) for x in manifest.get("template_cohort_participant_ids", [])]
    if expected_participant not in processed_ids or len(processed_ids) != len(set(processed_ids)):
        raise ValueError("Unexpected or duplicated processed participant set")
    if not cohort_ids or len(cohort_ids) != len(set(cohort_ids)) or not set(processed_ids).issubset(cohort_ids):
        raise ValueError("Invalid template cohort / processed participant membership")
    expected_splits = {
        "odd_even": {
            "half_A": [1, 3, 5, 7, 9],
            "half_B": [2, 4, 6, 8],
            "unused_blocks": [],
        },
        "front_back": {
            "half_A": [1, 2, 3, 4],
            "half_B": [6, 7, 8, 9],
            "unused_blocks": [5],
        },
    }
    split_manifest = manifest.get("block_split_definitions", {}).get("9", {})
    for name, expected in expected_splits.items():
        observed = split_manifest.get(name, {})
        for key, value in expected.items():
            if observed.get(key) != value:
                raise ValueError(f"Nine-block {name} split does not match blueprint: {key}")
    folds = manifest.get("folds", [])
    if len(folds) != expected_folds:
        raise ValueError(f"Expected {expected_folds} outer folds, found {len(folds)}")

    heldout_count = 0
    fold_summaries = []
    heldout_seen: list[str] = []
    for expected_fold, fold in enumerate(folds, start=1):
        fold_id = int(fold["fold_id"])
        if fold_id != expected_fold:
            raise ValueError("Fold IDs must be ordered and contiguous from 1")
        folder = output_dir / f"outer-fold-{fold_id:02d}"
        feature_path = folder / "fold_features.csv"
        spatial_path = folder / "spatial_template.json"
        if not feature_path.is_file() or not spatial_path.is_file():
            raise FileNotFoundError(f"Missing fold {fold_id} feature or spatial template")
        _verify_checksum(feature_path, fold.get("features_sha256"), f"Fold {fold_id} features")
        _verify_checksum(spatial_path, fold.get("spatial_template_sha256"), f"Fold {fold_id} spatial template")
        train_ids = [str(x) for x in fold.get("training_participants", [])]
        test_ids = [str(x) for x in fold.get("heldout_participants", [])]
        if not train_ids or not test_ids or set(train_ids).intersection(test_ids):
            raise ValueError(f"Fold {fold_id}: invalid training/held-out participant partition")
        if set(train_ids).union(test_ids) != set(cohort_ids):
            raise ValueError(f"Fold {fold_id}: training/held-out partition does not cover template cohort")
        if set(fold.get("processed_participants", [])) != set(processed_ids):
            raise ValueError(f"Fold {fold_id}: processed participant manifest mismatch")
        heldout_seen.extend(test_ids)
        features = pd.read_csv(feature_path)
        required = {
            "participant_id", "outer_fold_id", "outer_role", "n_blocks",
            "memory_network_stability_fisher_z",
            "passive_network_stability_fisher_z", "theta_power_db",
            "valid_epoch_count", "target_recall_rate", "bad_channel_count",
            "resting_signal_quality", "spatial_template_max_deviation_mm",
            "split_scheme", "source_half", "target_half",
            "memory_available_epoch_count", "passive_available_epoch_count",
            "network_epochs_used_memory", "network_epochs_used_passive",
            "balanced_epochs_per_block_condition",
            "channel_template_scope", "spatial_template_scope",
        }
        missing = required.difference(features.columns)
        if missing:
            raise ValueError(f"Fold {fold_id}: missing feature columns {sorted(missing)}")
        if set(features.participant_id.astype(str)) != set(processed_ids):
            raise ValueError(f"Fold {fold_id}: feature rows do not match processed participants")
        expected_roles = {pid: ("heldout" if pid in test_ids else "training") for pid in processed_ids}
        observed_roles = features.groupby(features.participant_id.astype(str)).outer_role.apply(lambda x: set(x.astype(str))).to_dict()
        for pid, role in expected_roles.items():
            if observed_roles.get(pid) != {role}:
                raise ValueError(f"Fold {fold_id}: incorrect outer role for {pid}; expected {role}")
        if set(features.outer_fold_id.astype(int)) != {fold_id}:
            raise ValueError(f"Fold {fold_id}: outer fold label mismatch")
        if set(features.n_blocks.astype(int)) != {9}:
            raise ValueError(f"Fold {fold_id}: pilot participant should have nine complete blocks")
        expected_split_rows = {
            ("odd_even", "A", "B"), ("odd_even", "B", "A"),
            ("front_back", "A", "B"), ("front_back", "B", "A"),
        }
        for participant_id, participant_rows in features.groupby("participant_id"):
            observed_split_rows = set(zip(
                participant_rows["split_scheme"].astype(str),
                participant_rows["source_half"].astype(str),
                participant_rows["target_half"].astype(str),
            ))
            if observed_split_rows != expected_split_rows or len(participant_rows) != 4:
                raise ValueError(
                    f"Fold {fold_id}: {participant_id} does not have the four reciprocal blueprint split rows"
                )
            for row in participant_rows.itertuples(index=False):
                if row.split_scheme == "odd_even":
                    n_source_blocks = 5 if row.source_half == "A" else 4
                elif row.split_scheme == "front_back":
                    n_source_blocks = 4
                else:
                    raise ValueError(f"Fold {fold_id}: unknown split scheme {row.split_scheme!r}")
                expected_used = (
                    int(n_source_blocks) * int(row.balanced_epochs_per_block_condition)
                )
                if (
                    int(row.network_epochs_used_memory) != expected_used
                    or int(row.network_epochs_used_passive) != expected_used
                ):
                    raise ValueError(
                        f"Fold {fold_id}: network-used epochs do not match the fixed "
                        "per-block/per-condition draw"
                    )
                if (
                    int(row.valid_epoch_count)
                    != int(row.memory_available_epoch_count) + int(row.passive_available_epoch_count)
                    or int(row.memory_available_epoch_count) < int(row.network_epochs_used_memory)
                    or int(row.passive_available_epoch_count) < int(row.network_epochs_used_passive)
                ):
                    raise ValueError(
                        f"Fold {fold_id}: valid_epoch_count does not preserve pre-subsampling "
                        "availability or falls below network-used epochs"
                    )
        role_values = set(features.outer_role.astype(str))
        if not role_values.issubset({"training", "heldout"}):
            raise ValueError(f"Fold {fold_id}: invalid outer-role labels")
        heldout_count += int(expected_roles[expected_participant] == "heldout")
        for col in ("memory_network_stability_fisher_z",
                    "passive_network_stability_fisher_z", "theta_power_db",
                    "target_recall_rate", "bad_channel_count",
                    "resting_signal_quality", "spatial_template_max_deviation_mm",
                    "memory_available_epoch_count", "passive_available_epoch_count",
                    "network_epochs_used_memory", "network_epochs_used_passive",
                    "balanced_epochs_per_block_condition"):
            if not np.isfinite(pd.to_numeric(features[col], errors="coerce")).all():
                raise ValueError(f"Fold {fold_id}: non-finite {col}")
        if not (features.channel_template_scope == "outer_training_fold_channel_intersection").all():
            raise ValueError(f"Fold {fold_id}: channel template scope is not fold-local")
        if not (features.spatial_template_scope ==
                "outer_training_fold_median_electrode_coordinates").all():
            raise ValueError(f"Fold {fold_id}: spatial template scope is not fold-local")

        for row in features.itertuples(index=False):
            if row.split_scheme == "odd_even":
                n_source_blocks = 5 if row.source_half == "A" else 4
            elif row.split_scheme == "front_back":
                n_source_blocks = 4
            else:
                raise ValueError(f"Fold {fold_id}: unknown split scheme {row.split_scheme!r}")
            expected_network_epochs = (
                int(n_source_blocks) * int(row.balanced_epochs_per_block_condition)
            )
            if (
                int(row.network_epochs_used_memory) != expected_network_epochs
                or int(row.network_epochs_used_passive) != expected_network_epochs
            ):
                raise ValueError(
                    f"Fold {fold_id}: network-used epoch count does not match the fixed "
                    "per-block/per-condition draw"
                )
            if (
                int(row.valid_epoch_count)
                != int(row.memory_available_epoch_count) + int(row.passive_available_epoch_count)
                or int(row.memory_available_epoch_count) < int(row.network_epochs_used_memory)
                or int(row.passive_available_epoch_count) < int(row.network_epochs_used_passive)
            ):
                raise ValueError(
                    f"Fold {fold_id}: valid_epoch_count must preserve pre-subsampling "
                    "availability and be >= network-used epochs in both conditions"
                )

        spatial = json.loads(spatial_path.read_text(encoding="utf-8"))
        channels = list(fold["channels"])
        if spatial.get("channels") != channels:
            raise ValueError(f"Fold {fold_id}: spatial-template channel order mismatch")
        if spatial.get("training_participants") != train_ids:
            raise ValueError(f"Fold {fold_id}: spatial template includes wrong training participants")
        positions = np.asarray(spatial.get("positions_mm"), dtype=float)
        if positions.shape != (len(channels), 3) or not np.isfinite(positions).all():
            raise ValueError(f"Fold {fold_id}: spatial template has invalid sensor coordinates")
        if len(channels) < 8 or int(fold["edge_count"]) != len(channels) * (len(channels) - 1) // 2:
            raise ValueError(f"Fold {fold_id}: inconsistent channel/edge count")
        expected_edges = [[channels[i], channels[j]] for i, j in zip(*np.triu_indices(len(channels), k=1))]
        if fold.get("edge_order") != expected_edges:
            raise ValueError(f"Fold {fold_id}: edge order does not match the channel upper triangle")
        if spatial.get("scope") != "outer_training_fold_sensor_space_geometry":
            raise ValueError(f"Fold {fold_id}: incorrect spatial-template scope")

        network_entries = fold.get("network_files", [])
        if len(network_entries) != len(processed_ids):
            raise ValueError(f"Fold {fold_id}: expected one network file per processed participant")
        expected_shape = (9, len(channels), len(channels))
        network_participants = set()
        for entry in network_entries:
            network_path = output_dir / entry["path"]
            if not network_path.is_file():
                raise FileNotFoundError(network_path)
            _verify_checksum(network_path, entry.get("sha256"), f"Fold {fold_id} network")
            participant_from_file = network_path.name.removesuffix("_block_networks.npz")
            if participant_from_file in network_participants:
                raise ValueError(f"Fold {fold_id}: duplicate network file for {participant_from_file}")
            network_participants.add(participant_from_file)
            with np.load(network_path, allow_pickle=False) as archive:
                blocks = np.asarray(archive["blocks"])
                saved_channels = archive["channels"].astype(str).tolist()
                memory = np.asarray(archive["memory_wpli2"], dtype=float)
                passive = np.asarray(archive["control_wpli2"], dtype=float)
            if memory.shape != expected_shape or passive.shape != expected_shape:
                raise ValueError(f"Fold {fold_id}: network array shape mismatch for {participant_from_file}")
            if not np.array_equal(blocks, np.arange(1, 10)):
                raise ValueError(f"Fold {fold_id}: expected blocks 1..9")
            if saved_channels != channels:
                raise ValueError(f"Fold {fold_id}: network channel order mismatch")
            for label, matrices in (("memory", memory), ("passive", passive)):
                if not np.isfinite(matrices).all():
                    raise ValueError(f"Fold {fold_id}: non-finite {label} connectivity")
                if not np.allclose(matrices, matrices.transpose(0, 2, 1), atol=1e-10):
                    raise ValueError(f"Fold {fold_id}: {label} matrices are not symmetric")
                if not np.allclose(np.diagonal(matrices, axis1=1, axis2=2), 0.0, atol=1e-12):
                    raise ValueError(f"Fold {fold_id}: {label} matrix diagonal is not zero")
                upper = matrices[:, np.triu_indices(len(channels), k=1)[0],
                                 np.triu_indices(len(channels), k=1)[1]]
                if not np.all(np.std(upper, axis=1) > 1e-12):
                    raise ValueError(f"Fold {fold_id}: {label} edge vector is constant in a block")
        if network_participants != set(processed_ids):
            raise ValueError(f"Fold {fold_id}: network files do not match processed participants")
        fold_summaries.append({
            "fold_id": fold_id,
            "role": "mixed" if len(role_values) > 1 else next(iter(role_values)),
            "n_feature_rows": int(len(features)),
            "n_channels": len(channels),
            "n_edges": int(fold["edge_count"]),
            "n_blocks": int(len(blocks)),
        })

    if heldout_count != 1:
        raise ValueError(f"Participant must be held out exactly once, observed {heldout_count}")
    if sorted(heldout_seen) != sorted(cohort_ids) or len(heldout_seen) != len(set(heldout_seen)):
        raise ValueError("Outer folds do not assign every template-cohort participant to held-out exactly once")
    forbidden = {".set", ".fdt", ".edf", ".bdf", ".vhdr", ".eeg"}
    leaked = [str(p.relative_to(output_dir)) for p in output_dir.rglob("*")
              if p.is_file() and p.suffix.lower() in forbidden]
    if leaked:
        raise ValueError(f"Raw EEG files must not appear in pilot outputs: {leaked}")
    return {
        "valid": True,
        "dataset_snapshot": manifest["dataset_snapshot"],
        "processed_participant": expected_participant,
        "n_folds": expected_folds,
        "heldout_exactly_once": True,
        "folds": fold_summaries,
        "confirmatory_model_ready": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--participant", default="sub-032")
    parser.add_argument("--n-folds", type=int, default=5)
    args = parser.parse_args()
    result = validate_pilot(args.out_dir, expected_participant=args.participant,
                             expected_folds=args.n_folds)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
