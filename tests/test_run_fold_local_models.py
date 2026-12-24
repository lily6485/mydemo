import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_fold_local_models.py"
_SPEC = importlib.util.spec_from_file_location("run_fold_local_models", _SCRIPT)
_RUNNER = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_RUNNER)


def _fixture(*, sensitivity=False):
    participants = [f"sub-{i:03d}" for i in range(1, 65)]
    if sensitivity:
        participants.append("sub-094")
    tables = {}
    manifest_folds = []
    for fold_id in range(1, 6):
        heldout = participants[(fold_id - 1) * 13: fold_id * 13]
        training = [pid for pid in participants if pid not in set(heldout)]
        rows = []
        for i, pid in enumerate(participants):
            role = "heldout" if pid in heldout else "training"
            for scheme, source, target in (
                ("odd_even", "A", "B"),
                ("odd_even", "B", "A"),
                ("front_back", "A", "B"),
                ("front_back", "B", "A"),
            ):
                n_blocks = 8 if sensitivity and pid == "sub-094" else 9
                n_source_blocks = (
                    (5 if n_blocks == 9 and source == "A" else 4)
                    if scheme == "odd_even" else 4
                )
                network_used = n_source_blocks * 30
                memory_available = network_used + 1 + (i % 2)
                passive_available = network_used + 2 + (i % 3)
                rows.append({
                    "participant_id": pid,
                    "outer_fold_id": fold_id,
                    "outer_role": role,
                    "n_blocks": n_blocks,
                    "split_scheme": scheme,
                    "source_half": source,
                    "target_half": target,
                    "target_recall_rate": 0.3 + i * 0.005 + (source == "B") * 0.01,
                    "theta_power_db": -1.0 + i * 0.01,
                    "bad_channel_count": float(i % 3),
                    "valid_epoch_count": float(memory_available + passive_available),
                    "memory_available_epoch_count": float(memory_available),
                    "passive_available_epoch_count": float(passive_available),
                    "network_epochs_used_memory": float(network_used),
                    "network_epochs_used_passive": float(network_used),
                    "balanced_epochs_per_block_condition": 30,
                    "resting_signal_quality": 6.0 + (i % 5),
                    "memory_network_stability_fisher_z": 0.1 + i * 0.002,
                    "passive_network_stability_fisher_z": 0.05 + i * 0.001,
                    "channel_template_scope": "outer_training_fold_channel_intersection",
                    "spatial_template_scope": "outer_training_fold_median_electrode_coordinates",
                    "channel_template_channels": "Fz,Cz,Pz",
                })
        tables[fold_id] = pd.DataFrame(rows)
        channels = ["Fz", "Cz", "Pz"]
        manifest_folds.append({
            "fold_id": fold_id,
            "training_participants": training,
            "heldout_participants": heldout,
            "channels": channels,
            "edge_count": 3,
            "edge_order": [["Fz", "Cz"], ["Fz", "Pz"], ["Cz", "Pz"]],
        })
    manifest = {
        "dataset_snapshot": "1.0.6",
        "template_cohort_participant_ids": participants,
        "processed_participant_ids": participants,
        "folds": manifest_folds,
    }
    return tables, manifest, participants


def test_model_runner_requires_full_64_primary_participant_cohort():
    tables, manifest, participants = _fixture()
    assert _RUNNER.validate_full_primary_cohort(tables, manifest) == participants



def test_model_runner_keeps_sub094_in_a_separate_65_person_sensitivity_cohort():
    tables, manifest, participants = _fixture(sensitivity=True)
    assert len(participants) == 65
    assert _RUNNER.validate_full_primary_cohort(
        tables, manifest, sensitivity=True
    ) == participants

    with pytest.raises(ValueError, match="exactly 64 unique participants"):
        _RUNNER.validate_full_primary_cohort(tables, manifest)

    tables[3].loc[tables[3].participant_id == "sub-094", "n_blocks"] = 9
    with pytest.raises(ValueError, match="must have 8 complete blocks"):
        _RUNNER.validate_full_primary_cohort(
            tables, manifest, sensitivity=True
        )

def test_model_runner_rejects_one_subject_pilot_as_cv_cohort():
    tables, manifest, _ = _fixture()
    manifest["processed_participant_ids"] = ["sub-001"]
    with pytest.raises(ValueError, match="All 64 participants in the selected cohort"):
        _RUNNER.validate_full_primary_cohort(tables, manifest)


def test_model_runner_checks_fold_roles_against_manifest():
    tables, manifest, _ = _fixture()
    tables[1].loc[tables[1].participant_id == "sub-014", "outer_role"] = "heldout"
    with pytest.raises(ValueError, match="does not match manifest partition"):
        _RUNNER.validate_full_primary_cohort(tables, manifest)


def test_candidate_qc_is_explicitly_development_only():
    tables, _manifest, _participants = _fixture()
    unchanged, source = _RUNNER.attach_qc(
        tables, None, allow_candidate_qc=True
    )
    assert source.endswith("not manually reviewed")
    assert set(unchanged) == set(tables)
    with pytest.raises(ValueError, match="reviewed QC table is required"):
        _RUNNER.attach_qc(tables, None, allow_candidate_qc=False)


def test_reviewed_qc_table_overwrites_candidate_values(tmp_path):
    tables, _manifest, participants = _fixture()
    qc = pd.DataFrame({
        "participant_id": participants,
        "bad_channel_count": [2] * 64,
        "resting_signal_quality": [8.5] * 64,
        "review_status": ["complete"] * 64,
    })
    path = tmp_path / "qc.csv"
    qc.to_csv(path, index=False)
    updated, source = _RUNNER.attach_qc(tables, path, allow_candidate_qc=False)
    assert source == "participant-level reviewed QC table"
    assert (updated[1].bad_channel_count == 2).all()
    assert (updated[1].resting_signal_quality == 8.5).all()



def _write_feature_run(root: Path):
    tables, manifest, _ = _fixture()
    fold_records = []
    for fold_id, frame in sorted(tables.items()):
        folder = root / f"outer-fold-{fold_id:02d}"
        folder.mkdir(parents=True)
        feature_path = folder / "fold_features.csv"
        spatial_path = folder / "spatial_template.json"
        frame.to_csv(feature_path, index=False)
        spatial_path.write_text(json.dumps({
            "channels": ["Fz", "Cz", "Pz"],
            "positions_mm": [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
            "training_participants": list(manifest["folds"][fold_id - 1]["training_participants"]),
            "scope": "outer_training_fold_sensor_space_geometry",
        }))
        fold_records.append({
            **manifest["folds"][fold_id - 1],
            "features_file": str(feature_path.relative_to(root)),
            "features_sha256": hashlib.sha256(feature_path.read_bytes()).hexdigest(),
            "spatial_template_file": str(spatial_path.relative_to(root)),
            "spatial_template_sha256": hashlib.sha256(spatial_path.read_bytes()).hexdigest(),
        })
    manifest.update({
        "dataset_git_commit": "a" * 40,
        "analysis_git_commit": "b" * 40,
        "folds": fold_records,
    })
    (root / "subject_major_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def test_model_runner_loads_only_checksummed_fold_features_and_spatial_templates(tmp_path):
    _write_feature_run(tmp_path)
    loaded, manifest = _RUNNER.load_fold_feature_tables(tmp_path)
    assert set(loaded) == {1, 2, 3, 4, 5}
    assert manifest["dataset_git_commit"] == "a" * 40
    assert len(loaded[1]) == 64 * 4

    spatial_path = tmp_path / manifest["folds"][0]["spatial_template_file"]
    spatial_path.write_text("{}")
    with pytest.raises(ValueError, match="spatial template SHA-256 mismatch"):
        _RUNNER.load_fold_feature_tables(tmp_path)


def test_model_runner_rejects_nonfinite_feature_values():
    tables, manifest, _ = _fixture()
    tables[1].loc[tables[1].participant_id == "sub-001", "theta_power_db"] = np.inf
    with pytest.raises(ValueError, match="NaN or infinity"):
        _RUNNER.validate_full_primary_cohort(tables, manifest)



def test_model_runner_rejects_valid_epoch_count_that_does_not_match_available_counts():
    tables, manifest, _ = _fixture()
    row_mask = (
        (tables[1].participant_id == "sub-001")
        & (tables[1].split_scheme == "odd_even")
        & (tables[1].source_half == "A")
    )
    tables[1].loc[row_mask, "valid_epoch_count"] -= 1
    with pytest.raises(ValueError, match=r"pre-subsampling memory\+passive available counts"):
        _RUNNER.validate_full_primary_cohort(tables, manifest)


def test_model_runner_rejects_valid_epoch_count_smaller_than_network_draw():
    tables, manifest, _ = _fixture()
    row_mask = (
        (tables[1].participant_id == "sub-001")
        & (tables[1].split_scheme == "odd_even")
        & (tables[1].source_half == "A")
    )
    tables[1].loc[row_mask, "memory_available_epoch_count"] = (
        tables[1].loc[row_mask, "network_epochs_used_memory"] - 1
    )
    tables[1].loc[row_mask, "valid_epoch_count"] = (
        tables[1].loc[row_mask, "memory_available_epoch_count"]
        + tables[1].loc[row_mask, "passive_available_epoch_count"]
    )
    with pytest.raises(ValueError, match=r"pre-subsampling memory\+passive available counts"):
        _RUNNER.validate_full_primary_cohort(tables, manifest)


def test_reviewed_qc_requires_exact_complete_finite_primary_coverage(tmp_path):
    tables, _manifest, participants = _fixture()
    qc = pd.DataFrame({
        "participant_id": participants[:-1],
        "bad_channel_count": [1] * 63,
        "resting_signal_quality": [7.0] * 63,
        "review_status": ["complete"] * 63,
    })
    qc_path = tmp_path / "qc.csv"
    qc.to_csv(qc_path, index=False)
    with pytest.raises(ValueError, match="exactly match"):
        _RUNNER.attach_qc(tables, qc_path, allow_candidate_qc=False)

    qc = pd.DataFrame({
        "participant_id": participants,
        "bad_channel_count": [1] * 64,
        "resting_signal_quality": [7.0] * 64,
        "review_status": ["complete"] * 64,
    })
    qc.loc[0, "resting_signal_quality"] = np.inf
    qc.to_csv(qc_path, index=False)
    with pytest.raises(ValueError, match="non-finite"):
        _RUNNER.attach_qc(tables, qc_path, allow_candidate_qc=False)


def test_runner_api_keeps_confirmatory_mode_disabled_and_requires_2000_bootstraps():
    with pytest.raises(RuntimeError, match="Confirmatory execution is disabled"):
        _RUNNER.run_models(
            Path("/no/features"), Path("/no/output"),
            qc_path=None, exploratory=False, allow_candidate_qc=False,
            n_boot=2000, seed=1,
        )
    with pytest.raises(ValueError, match="at least 2,000"):
        _RUNNER.run_models(
            Path("/no/features"), Path("/no/output"),
            qc_path=None, exploratory=True, allow_candidate_qc=True,
            n_boot=1999, seed=1,
        )



def test_synthetic_full_cohort_model_run_writes_blueprint_outputs(tmp_path):
    features_root = tmp_path / "synthetic-features"
    output_root = tmp_path / "synthetic-model-output"
    _write_feature_run(features_root)

    participants = sorted(_fixture()[2])
    qc = pd.DataFrame({
        "participant_id": participants,
        "bad_channel_count": [i % 3 for i in range(64)],
        "resting_signal_quality": [7.0 + i * 0.02 for i in range(64)],
        "review_status": ["complete"] * 64,
    })
    qc_path = tmp_path / "reviewed-qc.csv"
    qc.to_csv(qc_path, index=False)

    report = _RUNNER.run_models(
        features_root,
        output_root,
        qc_path=qc_path,
        exploratory=True,
        allow_candidate_qc=False,
        n_boot=2000,
        seed=20271223,
    )

    predictions = pd.read_csv(output_root / "out_of_fold_predictions.csv")
    reliability = pd.read_csv(output_root / "split_half_reliability.csv")
    comparisons = json.loads(
        (output_root / "comparison_report.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (output_root / "model_run_manifest.json").read_text(encoding="utf-8")
    )

    assert len(predictions) == 64 * 4
    assert predictions.participant_id.nunique() == 64
    assert set(predictions.outer_role) == {"heldout"}
    assert set(predictions.prediction_direction) == {"A->B", "B->A"}
    assert set(reliability.network_condition) == {"memory", "passive"}
    assert set(reliability.split_scheme) == {"odd_even", "front_back"}
    assert set(comparisons) == {
        "memory_vs_qc_baseline",
        "passive_negative_control_vs_qc_baseline",
        "memory_beyond_passive_control",
    }
    qc_predictors = [
        "theta_power_db", "bad_channel_count",
        "valid_epoch_count", "resting_signal_quality",
    ]
    assert comparisons["memory_vs_qc_baseline"]["baseline_predictors"] == qc_predictors
    assert comparisons["memory_vs_qc_baseline"]["augmented_predictors"] == (
        qc_predictors + ["memory_network_stability_fisher_z"]
    )
    assert comparisons["passive_negative_control_vs_qc_baseline"]["baseline_predictors"] == qc_predictors
    assert comparisons["passive_negative_control_vs_qc_baseline"]["augmented_predictors"] == (
        qc_predictors + ["passive_network_stability_fisher_z"]
    )
    assert comparisons["memory_beyond_passive_control"]["baseline_predictors"] == (
        qc_predictors + ["passive_network_stability_fisher_z"]
    )
    assert comparisons["memory_beyond_passive_control"]["augmented_predictors"] == (
        qc_predictors + [
            "passive_network_stability_fisher_z",
            "memory_network_stability_fisher_z",
        ]
    )
    assert "prediction_passive_baseline" in predictions
    assert "passive_baseline_error" in predictions
    assert manifest["confirmatory"] is False
    assert manifest["n_participants"] == 64
    assert manifest["n_split_direction_rows"] == 256
    assert manifest["n_bootstrap"] == 2000
    assert manifest["qc_source"] == "participant-level reviewed QC table"
    assert report["analysis_status"] == "exploratory_provisional_preprocessing_or_qc"



def test_loader_rejects_spatial_template_training_participant_leakage_even_with_new_checksum(tmp_path):
    _write_feature_run(tmp_path)
    manifest_path = tmp_path / "subject_major_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fold = manifest["folds"][0]
    spatial_path = tmp_path / fold["spatial_template_file"]
    spatial = json.loads(spatial_path.read_text(encoding="utf-8"))
    spatial["training_participants"] = list(fold["training_participants"]) + [
        fold["heldout_participants"][0]
    ]
    spatial_path.write_text(json.dumps(spatial))
    fold["spatial_template_sha256"] = hashlib.sha256(
        spatial_path.read_bytes()
    ).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2))

    with pytest.raises(ValueError, match="spatial template training IDs"):
        _RUNNER.load_fold_feature_tables(tmp_path)


def test_loader_rejects_wrong_named_upper_triangle_edge_order(tmp_path):
    _write_feature_run(tmp_path)
    manifest_path = tmp_path / "subject_major_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["folds"][0]["edge_order"] = [
        ["Cz", "Pz"], ["Fz", "Pz"], ["Fz", "Cz"]
    ]
    manifest_path.write_text(json.dumps(manifest, indent=2))

    with pytest.raises(ValueError, match="manifest edge order"):
        _RUNNER.load_fold_feature_tables(tmp_path)



def test_model_runner_refuses_to_mix_primary_and_sensitivity_output_directories(tmp_path):
    output_dir = tmp_path / "shared-output"
    output_dir.mkdir()
    (output_dir / "model_run_manifest.json").write_text(json.dumps({
        "cohort_type": "64_person_primary_nine_block"
    }))
    with pytest.raises(ValueError, match="different cohort type"):
        _RUNNER.run_models(
            tmp_path / "nonexistent-features",
            output_dir,
            qc_path=None,
            exploratory=True,
            allow_candidate_qc=True,
            n_boot=2000,
            seed=1,
            sensitivity=True,
        )
