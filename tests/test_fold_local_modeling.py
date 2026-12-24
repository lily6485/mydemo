import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import r2_score

from cogsci_network_stability.fold_local_modeling import (
    bootstrap_reciprocal_direction_delta_r2,
    run_fold_local_nested_prediction,
    summarize_paired_delta_r2,
    summarize_reciprocal_direction_delta_r2,
)


def test_nested_prediction_is_heldout_only_and_uses_train_fit():
    tables = {}
    for fold_id in range(1, 6):
        rows = []
        for role, start in (("training", 0), ("heldout", 20)):
            for i in range(20):
                pid = f"p{start+i}"
                x = float(i + start / 10)
                rows.append({
                    "participant_id": pid, "outer_fold_id": fold_id,
                    "outer_role": role, "split_scheme": "odd_even",
                    "source_half": "A", "target_half": "B",
                    "target_recall_rate": 0.2 + 0.01*x,
                    "theta_power_db": x, "bad_channel_count": float(i % 3),
                    "valid_epoch_count": float(10+i), "resting_signal_quality": float(i % 5),
                    "memory_network_stability_fisher_z": x * 0.5,
                })
        tables[fold_id] = pd.DataFrame(rows)
    pred = run_fold_local_nested_prediction(tables, inner_folds=3)
    assert len(pred) == 100
    assert set(pred.outer_role) == {"heldout"}
    assert set(pred.prediction_direction) == {"A->B"}
    assert np.allclose(
        pred.baseline_error,
        pred.target_recall_rate - pred.prediction_baseline,
    )
    assert np.allclose(
        pred.augmented_error,
        pred.target_recall_rate - pred.prediction_augmented,
    )
    summary = summarize_paired_delta_r2(pred)
    assert summary["n_participants"] == 20
    assert summary["n_rows"] == 100


def test_nested_prediction_blocks_missing_qc_covariates():
    frame = pd.DataFrame({
        "participant_id": ["a", "b"], "outer_fold_id": [1, 1],
        "outer_role": ["training", "heldout"], "target_recall_rate": [0.2, 0.3],
        "theta_power_db": [1., 2.], "valid_epoch_count": [5., 5.],
        "memory_network_stability_fisher_z": [0.1, 0.2],
        "bad_channel_count": [float("nan"), float("nan")],
        "resting_signal_quality": [float("nan"), float("nan")],
    })
    with pytest.raises(ValueError, match="missing model values"):
        run_fold_local_nested_prediction({1: frame}, inner_folds=2)


def test_participant_cluster_bootstrap_is_reproducible_and_paired():
    import numpy as np
    from cogsci_network_stability.fold_local_modeling import bootstrap_paired_delta_r2

    rng = np.random.default_rng(42)
    rows = []
    for i in range(30):
        y = 0.3 + i * 0.01 + rng.normal(0, 0.03)
        for split in range(2):
            base = y + rng.normal(0, 0.12)
            aug = y + rng.normal(0, 0.07)
            rows.append({
                "participant_id": f"p{i}", "target_recall_rate": y,
                "prediction_baseline": base, "prediction_augmented": aug,
                "split_scheme": f"split{split}",
            })
    frame = pd.DataFrame(rows)
    a = bootstrap_paired_delta_r2(frame, n_boot=300, seed=7)
    b = bootstrap_paired_delta_r2(frame, n_boot=300, seed=7)
    assert a == b
    assert a["n_participants"] == 30
    assert a["n_boot_valid"] >= 270
    assert a["ci95_low"] <= a["delta_r2"] or a["ci95_high"] >= a["delta_r2"]


def test_passive_control_uses_same_nested_prediction_path():
    from cogsci_network_stability.fold_local_modeling import run_passive_control_nested_prediction

    tables = {}
    for fold_id in range(1, 6):
        rows = []
        for role, start in (("training", 0), ("heldout", 20)):
            for i in range(20):
                x = float(i + start / 10)
                rows.append({
                    "participant_id": f"p{start+i}", "outer_fold_id": fold_id,
                    "outer_role": role, "target_recall_rate": 0.2 + 0.01*x,
                    "theta_power_db": x, "bad_channel_count": float(i % 3),
                    "valid_epoch_count": float(10+i), "resting_signal_quality": float(i % 5),
                    "passive_network_stability_fisher_z": x * 0.3,
                })
        tables[fold_id] = pd.DataFrame(rows)
    pred = run_passive_control_nested_prediction(tables, inner_folds=3)
    assert len(pred) == 100
    assert set(pred.outer_role) == {"heldout"}


def test_split_half_reliability_uses_each_participant_once_and_bootstraps():
    import numpy as np
    from cogsci_network_stability.fold_local_modeling import summarize_split_half_reliability

    participants = [f"p{i:02d}" for i in range(20)]
    tables = {}
    for fold_id in range(1, 6):
        rows = []
        for i, pid in enumerate(participants):
            role = "heldout" if i % 5 == fold_id - 1 else "training"
            for scheme_index, scheme in enumerate(("odd_even", "front_back")):
                a = 0.1 + i * 0.03 + scheme_index * 0.01
                b = 0.12 + i * 0.028 + ((i % 3) - 1) * 0.004
                passive_a = 0.2 + i * 0.02 + scheme_index * 0.005
                passive_b = 0.18 + i * 0.021 + ((i % 4) - 1.5) * 0.003
                for source, target, memory, passive in (
                    ("A", "B", a, passive_a),
                    ("B", "A", b, passive_b),
                ):
                    rows.append({
                        "participant_id": pid,
                        "outer_fold_id": fold_id,
                        "outer_role": role,
                        "split_scheme": scheme,
                        "source_half": source,
                        "target_half": target,
                        "memory_network_stability_fisher_z": memory,
                        "passive_network_stability_fisher_z": passive,
                    })
        tables[fold_id] = pd.DataFrame(rows)

    result = summarize_split_half_reliability(tables, n_boot=300, seed=17)
    assert len(result) == 4
    assert set(result["network_condition"]) == {"memory", "passive"}
    assert set(result["split_scheme"]) == {"odd_even", "front_back"}
    assert set(result["n_participants"]) == {20}
    assert set(result["outer_rows_used"]) == {"heldout_only"}
    assert (result["n_boot_valid"] >= 270).all()
    assert (result["ci95_low"] <= result["pearson_r"]).all()
    assert (result["pearson_r"] <= result["ci95_high"]).all()


def test_split_half_reliability_rejects_duplicate_heldout_participant():
    from cogsci_network_stability.fold_local_modeling import summarize_split_half_reliability

    rows = []
    for fold_id in (1, 2):
        for source, target, value in (("A", "B", 0.1), ("B", "A", 0.2)):
            rows.append({
                "participant_id": "p1", "outer_fold_id": fold_id,
                "outer_role": "heldout", "split_scheme": "odd_even",
                "source_half": source, "target_half": target,
                "memory_network_stability_fisher_z": value,
                "passive_network_stability_fisher_z": value + 0.1,
            })
    with pytest.raises(ValueError, match="exactly one outer fold"):
        summarize_split_half_reliability({1: pd.DataFrame(rows[:2]), 2: pd.DataFrame(rows[2:])})


def test_split_half_reliability_rejects_missing_reciprocal_half():
    from cogsci_network_stability.fold_local_modeling import summarize_split_half_reliability

    frame = pd.DataFrame([{
        "participant_id": "p1", "outer_fold_id": 1,
        "outer_role": "heldout", "split_scheme": "odd_even",
        "source_half": "A", "target_half": "B",
        "memory_network_stability_fisher_z": 0.1,
        "passive_network_stability_fisher_z": 0.2,
    }])
    with pytest.raises(ValueError, match="two reciprocal rows"):
        summarize_split_half_reliability({1: frame})



def _reciprocal_prediction_fixture():
    rows = []
    participants = [f"p{i:02d}" for i in range(24)]
    for scheme_index, scheme in enumerate(("odd_even", "front_back")):
        for i, pid in enumerate(participants):
            for source, target in (("A", "B"), ("B", "A")):
                direction_offset = 0.0 if source == "A" else 0.15
                scheme_offset = 0.0 if scheme == "odd_even" else 0.07
                y = 0.25 + 0.012 * i + direction_offset + scheme_offset
                noise = np.sin(i * 0.83 + scheme_index * 0.31 + direction_offset)
                baseline = y + 0.07 * noise + 0.01 * (i % 3)
                augmented = y + 0.035 * noise + 0.004 * (i % 3)
                rows.append({
                    "participant_id": pid,
                    "split_scheme": scheme,
                    "source_half": source,
                    "target_half": target,
                    "outer_fold_id": (i % 5) + 1,
                    "target_recall_rate": y,
                    "prediction_baseline": baseline,
                    "prediction_augmented": augmented,
                })
    return pd.DataFrame(rows)


def test_reciprocal_direction_delta_r2_is_averaged_within_each_scheme():
    frame = _reciprocal_prediction_fixture()
    result = summarize_reciprocal_direction_delta_r2(frame)
    assert set(result.split_scheme) == {"odd_even", "front_back"}
    assert set(result.n_participants) == {24}
    for _, row in result.iterrows():
        subset = frame.loc[frame.split_scheme == row.split_scheme]
        directional = {}
        for source, target in (("A", "B"), ("B", "A")):
            part = subset.loc[
                (subset.source_half == source) & (subset.target_half == target)
            ]
            y = part.target_recall_rate.to_numpy()
            delta = (
                r2_score(y, part.prediction_augmented.to_numpy())
                - r2_score(y, part.prediction_baseline.to_numpy())
            )
            directional[f"{source}->{target}"] = delta
        assert row.delta_r2_A_to_B == pytest.approx(directional["A->B"])
        assert row.delta_r2_B_to_A == pytest.approx(directional["B->A"])
        assert row.delta_r2 == pytest.approx(np.mean(list(directional.values())))
        assert row.direction_aggregation == (
            "unweighted_mean_of_reciprocal_A_to_B_and_B_to_A_delta_R2"
        )


def test_reciprocal_direction_bootstrap_keeps_both_directions_together():
    frame = _reciprocal_prediction_fixture()
    first = bootstrap_reciprocal_direction_delta_r2(frame, n_boot=300, seed=19)
    second = bootstrap_reciprocal_direction_delta_r2(frame, n_boot=300, seed=19)
    pd.testing.assert_frame_equal(first, second)
    point = summarize_reciprocal_direction_delta_r2(frame)
    for _, row in first.iterrows():
        expected = point.loc[point.split_scheme == row.split_scheme, "delta_r2"].iloc[0]
        assert row.delta_r2 == pytest.approx(expected)
        assert row.n_participants == 24
        assert row.n_boot_valid >= 270
        assert row.ci95_low <= row.delta_r2 <= row.ci95_high
        assert row.bootstrap_unit == "participant; reciprocal directions kept together"


def test_reciprocal_direction_summary_rejects_missing_or_duplicate_direction():
    frame = _reciprocal_prediction_fixture()
    incomplete = frame.drop(
        frame.index[
            (frame.participant_id == "p00")
            & (frame.split_scheme == "odd_even")
            & (frame.source_half == "B")
        ][0]
    )
    with pytest.raises(ValueError, match="two reciprocal"):
        summarize_reciprocal_direction_delta_r2(incomplete)

    duplicate = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate participant/split/direction"):
        summarize_reciprocal_direction_delta_r2(duplicate)
