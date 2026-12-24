import hashlib
import json

import numpy as np
import pandas as pd
import pytest

import importlib.util
from pathlib import Path

_validator_path = Path(__file__).resolve().parents[1] / "scripts" / "validate_subject_major_pilot.py"
_spec = importlib.util.spec_from_file_location("validate_subject_major_pilot", _validator_path)
_validator = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_validator)
validate_pilot = _validator.validate_pilot


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_pilot(root, *, constant_edges=False, reverse_edge_order=False):
    channels = [f"E{i}" for i in range(8)]
    cohort = ["sub-032", "sub-001", "sub-002", "sub-003", "sub-004"]
    heldout_order = ["sub-001", "sub-002", "sub-032", "sub-003", "sub-004"]
    folds = []
    for fold_id in range(1, 6):
        folder = root / f"outer-fold-{fold_id:02d}"
        networks = folder / "block_networks"
        networks.mkdir(parents=True)
        role = "heldout" if fold_id == 3 else "training"
        split_rows = [
            ("odd_even", "A", "B"), ("odd_even", "B", "A"),
            ("front_back", "A", "B"), ("front_back", "B", "A"),
        ]
        source_block_counts = [5, 4, 4, 4]
        balanced_per_cell = [30] * 4
        network_used = [n * 30 for n in source_block_counts]
        memory_available = [n + 2 for n in network_used]
        passive_available = [n + 3 for n in network_used]
        valid_available = [
            memory + passive
            for memory, passive in zip(memory_available, passive_available)
        ]
        features = pd.DataFrame({
            "participant_id": ["sub-032"] * 4,
            "outer_fold_id": [fold_id] * 4,
            "outer_role": [role] * 4,
            "n_blocks": [9] * 4,
            "split_scheme": [row[0] for row in split_rows],
            "source_half": [row[1] for row in split_rows],
            "target_half": [row[2] for row in split_rows],
            "memory_network_stability_fisher_z": np.linspace(.1, .4, 4),
            "passive_network_stability_fisher_z": np.linspace(.2, .5, 4),
            "theta_power_db": np.linspace(-2, -1, 4),
            "valid_epoch_count": valid_available,
            "memory_available_epoch_count": memory_available,
            "passive_available_epoch_count": passive_available,
            "network_epochs_used_memory": network_used,
            "network_epochs_used_passive": network_used,
            "balanced_epochs_per_block_condition": balanced_per_cell,
            "target_recall_rate": np.linspace(.5, .8, 4),
            "bad_channel_count": [1] * 4,
            "resting_signal_quality": [12.5] * 4,
            "spatial_template_max_deviation_mm": [0.2] * 4,
            "channel_template_scope": ["outer_training_fold_channel_intersection"] * 4,
            "spatial_template_scope": ["outer_training_fold_median_electrode_coordinates"] * 4,
        })
        features.to_csv(folder / "fold_features.csv", index=False)
        spatial = {
            "channels": channels,
            "positions_mm": [[float(i), 0.0, 0.0] for i in range(8)],
            "scope": "outer_training_fold_sensor_space_geometry",
            "training_participants": [pid for pid in cohort if pid != heldout_order[fold_id - 1]],
        }
        spatial_path = folder / "spatial_template.json"
        spatial_path.write_text(json.dumps(spatial))
        base = np.zeros((9, 8, 8), dtype=float)
        for block in range(9):
            values = np.full(28, 0.1 if constant_edges else 0.1 + block * .001)
            if not constant_edges:
                values += np.arange(28) * .001
            base[block][np.triu_indices(8, 1)] = values
            base[block] += base[block].T
        path = networks / "sub-032_block_networks.npz"
        np.savez_compressed(path, blocks=np.arange(1, 10), channels=np.asarray(channels),
                            memory_wpli2=base, control_wpli2=base * .8)
        heldout = [heldout_order[fold_id - 1]]
        training = [pid for pid in cohort if pid not in heldout]
        edges = [[channels[i], channels[j]] for i, j in zip(*np.triu_indices(8, k=1))]
        if reverse_edge_order and fold_id == 1:
            edges = list(reversed(edges))
        folds.append({
            "fold_id": fold_id,
            "training_participants": training,
            "heldout_participants": heldout,
            "processed_participants": ["sub-032"],
            "channels": channels,
            "edge_count": 28,
            "edge_order": edges,
            "spatial_template_file": str(spatial_path.relative_to(root)),
            "spatial_template_sha256": _digest(spatial_path),
            "features_file": str((folder / "fold_features.csv").relative_to(root)),
            "features_sha256": _digest(folder / "fold_features.csv"),
            "network_files": [{"path": str(path.relative_to(root)), "sha256": _digest(path)}],
        })
    (root / "subject_major_manifest.json").write_text(json.dumps({
        "dataset_snapshot": "1.0.6",
        "dataset_git_commit": "a" * 40,
        "analysis_git_commit": "b" * 40,
        "confirmatory_model_ready": False,
        "processed_participant_ids": ["sub-032"],
        "template_cohort_participant_ids": cohort,
        "block_split_definitions": {
            "9": {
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
        },
        "folds": folds,
    }))


def test_real_data_pilot_validator_checks_five_folds_and_single_holdout(tmp_path):
    _write_pilot(tmp_path)
    result = validate_pilot(tmp_path)
    assert result["valid"] is True
    assert result["heldout_exactly_once"] is True
    assert result["n_folds"] == 5


def test_real_data_pilot_validator_rejects_constant_edge_vectors(tmp_path):
    _write_pilot(tmp_path, constant_edges=True)
    with pytest.raises(ValueError, match="edge vector is constant"):
        validate_pilot(tmp_path)


def test_real_data_pilot_validator_rejects_wrong_upper_triangle_edge_order(tmp_path):
    _write_pilot(tmp_path, reverse_edge_order=True)
    with pytest.raises(ValueError, match="edge order"):
        validate_pilot(tmp_path)



def test_real_data_pilot_validator_rejects_valid_epoch_count_below_network_use(tmp_path):
    _write_pilot(tmp_path)
    feature_path = tmp_path / "outer-fold-01" / "fold_features.csv"
    features = pd.read_csv(feature_path)
    features.loc[0, "valid_epoch_count"] = (
        features.loc[0, "network_epochs_used_memory"]
        + features.loc[0, "network_epochs_used_passive"] - 1
    )
    features.to_csv(feature_path, index=False)
    manifest_path = tmp_path / "subject_major_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["folds"][0]["features_sha256"] = _digest(feature_path)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="valid_epoch_count"):
        validate_pilot(tmp_path)



def test_real_data_pilot_validator_rejects_valid_epoch_count_below_network_use(tmp_path):
    _write_pilot(tmp_path)
    feature_path = tmp_path / "outer-fold-01" / "fold_features.csv"
    features = pd.read_csv(feature_path)
    features.loc[0, "valid_epoch_count"] = (
        features.loc[0, "network_epochs_used_memory"]
        + features.loc[0, "network_epochs_used_passive"] - 1
    )
    features.to_csv(feature_path, index=False)
    manifest_path = tmp_path / "subject_major_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["folds"][0]["features_sha256"] = _digest(feature_path)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="valid_epoch_count"):
        validate_pilot(tmp_path)
