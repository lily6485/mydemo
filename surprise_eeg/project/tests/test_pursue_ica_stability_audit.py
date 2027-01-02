import numpy as np

from scripts.run_pursue_ica_stability_audit import map_correlations


def test_map_correlations_is_sign_invariant_after_absolute_matching():
    maps = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    flipped = maps.copy()
    flipped[:, 1] *= -1
    corr = map_correlations(maps, flipped)
    assert corr.shape == (3, 3)
    assert np.allclose(np.abs(np.diag(corr)), 1.0)


def test_map_correlations_returns_finite_values_for_nonzero_maps():
    a = np.array([[1.0, 1.0], [0.0, 2.0], [0.0, 0.0]])
    b = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    corr = map_correlations(a, b)
    assert corr.shape == (2, 2)
    assert np.isfinite(corr).all()



def test_validate_component_maps_checks_rank_and_channel_dimensions():
    from scripts.run_pursue_ica_stability_audit import validate_component_maps

    maps = np.eye(3)
    checked = validate_component_maps(maps, ["F3", "Cz", "Pz"], 3, "sub-1", 1)
    assert checked.shape == (3, 3)


def test_validate_component_maps_rejects_nonfinite_and_zero_maps():
    import pytest
    from scripts.run_pursue_ica_stability_audit import validate_component_maps

    with pytest.raises(ValueError, match="non-finite"):
        validate_component_maps(np.array([[1.0, np.nan], [0.0, 1.0]]),
                                ["F3", "Cz"], 2, "sub-1", 1)
    with pytest.raises(ValueError, match="zero-norm"):
        validate_component_maps(np.array([[1.0, 0.0], [0.0, 0.0]]),
                                ["F3", "Cz"], 2, "sub-1", 1)


def test_validate_component_maps_rejects_rank_mismatch():
    import pytest
    from scripts.run_pursue_ica_stability_audit import validate_component_maps

    with pytest.raises(ValueError, match="shape"):
        validate_component_maps(np.eye(2), ["F3", "Cz"], 3, "sub-1", 1)

def test_map_correlations_rejects_spatially_constant_maps():
    import pytest
    from scripts.run_pursue_ica_stability_audit import map_correlations

    constant = np.ones((4, 2))
    with pytest.raises(ValueError, match="vary across channels"):
        map_correlations(constant, constant)


def test_full_montage_classifier_selects_original_27_channels(tmp_path):
    import pandas as pd
    from types import SimpleNamespace
    from scripts.run_pursue_ica_stability_audit import (
        FULL_SCALP_27, classify_full_montage_channels,
    )

    names = FULL_SCALP_27 + ["TP9", "TP10", "HEOG_R", "HEOG_L", "VEOG_L"]
    path = tmp_path / "channels.tsv"
    pd.DataFrame({"name": names}).to_csv(path, sep="\t", index=False)
    scalp, eog, mapping, missing = classify_full_montage_channels(
        SimpleNamespace(ch_names=names), path
    )
    assert scalp == FULL_SCALP_27
    assert len(scalp) == 27
    assert len(eog) == 3
    assert mapping["TP9"] == "TP9"
    assert mapping["TP10"] == "TP10"
    assert missing == []


def test_full_montage_classifier_rejects_missing_original_sensor(tmp_path):
    import pandas as pd
    import pytest
    from types import SimpleNamespace
    from scripts.run_pursue_ica_stability_audit import (
        FULL_SCALP_27, classify_full_montage_channels,
    )

    # Preserve the expected 29 EEG + 3 EOG count, but substitute an
    # alternative montage: FC3 is absent; FC5/FC1 are present.
    names = [name for name in FULL_SCALP_27 if name != "FC3"] + [
        "FC5", "TP9", "TP10", "HEOG_R", "HEOG_L", "VEOG_L"
    ]
    path = tmp_path / "channels.tsv"
    pd.DataFrame({"name": names}).to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="original 27-channel montage"):
        classify_full_montage_channels(SimpleNamespace(ch_names=names), path)


def test_matched_component_rows_preserves_component_indices_and_signed_values():
    from scripts.run_pursue_ica_stability_audit import matched_component_rows

    corr = np.array([
        [-0.99, 0.10, 0.00],
        [0.05, 0.92, 0.10],
        [0.00, 0.10, -0.81],
    ])
    rows = matched_component_rows("sub-1", 11, 22, corr)
    assert len(rows) == 3
    assert [r["reference_component_index_0based"] for r in rows] == [0, 1, 2]
    assert [r["comparison_component_index_0based"] for r in rows] == [0, 1, 2]
    assert np.allclose(
        [r["signed_spatial_correlation"] for r in rows],
        [-0.99, 0.92, -0.81],
    )
    assert np.allclose(
        [r["absolute_spatial_correlation"] for r in rows],
        [0.99, 0.92, 0.81],
    )


def test_montage_channel_rename_map_matches_case_insensitive_standard_labels():
    from scripts.run_pursue_ica_stability_audit import montage_channel_rename_map

    channels = ["FP1", "FP2", "F3", "Cz"]
    montage_names = ["Fp1", "Fp2", "F3", "Cz", "Pz"]
    assert montage_channel_rename_map(channels, montage_names) == {
        "FP1": "Fp1",
        "FP2": "Fp2",
    }


def test_montage_channel_rename_map_rejects_unknown_sensor():
    import pytest
    from scripts.run_pursue_ica_stability_audit import montage_channel_rename_map

    with pytest.raises(ValueError, match="Channels absent from standard montage"):
        montage_channel_rename_map(["FP1", "FC3"], ["Fp1", "Fp2", "F3"])


def test_recurrent_low_match_summary_separates_recurrent_and_single_comparison_flags():
    from scripts.run_pursue_ica_stability_audit import summarize_recurrent_low_matches

    rows = [
        {"subject": "s1", "reference_component_index_0based": 0, "comparison_seed": 2, "absolute_spatial_correlation": .60},
        {"subject": "s1", "reference_component_index_0based": 0, "comparison_seed": 3, "absolute_spatial_correlation": .65},
        {"subject": "s1", "reference_component_index_0based": 1, "comparison_seed": 2, "absolute_spatial_correlation": .75},
        {"subject": "s1", "reference_component_index_0based": 1, "comparison_seed": 3, "absolute_spatial_correlation": .95},
        {"subject": "s1", "reference_component_index_0based": 2, "comparison_seed": 2, "absolute_spatial_correlation": .95},
        {"subject": "s1", "reference_component_index_0based": 2, "comparison_seed": 3, "absolute_spatial_correlation": .96},
    ]
    summary = summarize_recurrent_low_matches(rows)
    assert summary["n_reference_components"] == 3
    assert summary["thresholds"]["0.80"] == {
        "recurrent_low_both_comparisons": 1,
        "single_comparison_low": 1,
        "no_low_comparison": 1,
        "total_reference_components": 3,
    }


def test_recurrent_low_match_summary_rejects_missing_seed_comparison():
    import pytest
    from scripts.run_pursue_ica_stability_audit import summarize_recurrent_low_matches

    rows = [
        {"subject": "s1", "reference_component_index_0based": 0, "comparison_seed": 2, "absolute_spatial_correlation": .60},
    ]
    with pytest.raises(ValueError, match="exactly two"):
        summarize_recurrent_low_matches(rows)
