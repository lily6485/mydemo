import numpy as np
import pandas as pd
import pytest

from scripts.run_pursue_eeg_preprocessing import (
    SCALP,
    build_sequence_predictors,
    canonical_channel,
    classify_channels,
    same_category_as_previous,
)


class FakeRaw:
    def __init__(self, names):
        self.ch_names = list(names)


def test_canonical_mastoid_alias_is_symmetric():
    assert canonical_channel("Mastoid L") == canonical_channel("TP9") == "tp9"
    assert canonical_channel("Mastoid R") == canonical_channel("TP10") == "tp10"


def test_classify_channels_uses_bids_roles_and_maps_mastoid_alias(tmp_path):
    bids = [
        "FP1", "Fz", "F3", "F7", "FC3", "C3", "C5", "TP9", "CPz", "Pz",
        "P3", "P7", "PO3", "PO7", "O1", "Oz", "FP2", "F4", "F8", "FC4",
        "Cz", "C4", "C6", "TP10", "P4", "P8", "PO4", "PO8", "O2",
        "HEOG R", "HEOG L", "VEOG L",
    ]
    raw_names = ["Mastoid L" if x == "TP9" else "Mastoid R" if x == "TP10" else x for x in bids]
    path = tmp_path / "channels.tsv"
    pd.DataFrame({"name": bids, "type": ["n/a"] * 32, "units": ["n/a"] * 32}).to_csv(
        path, sep="\t", index=False
    )
    scalp, eog, mapping = classify_channels(FakeRaw(raw_names), path)
    assert len(scalp) == 17 and len(eog) == 3
    assert [canonical_channel(ch) for ch in scalp] == [canonical_channel(ch) for ch in SCALP]
    assert canonical_channel(mapping["TP9"]) == "tp9"
    assert canonical_channel(mapping["TP10"]) == "tp10"
    assert canonical_channel(mapping["HEOG_L"]) == "heogl"
    assert canonical_channel(mapping["HEOG_R"]) == "heogr"
    assert canonical_channel(mapping["VEOG_L"]) == "veogl"


def test_classify_channels_fails_on_unmapped_or_wrong_channel_count(tmp_path):
    path = tmp_path / "channels.tsv"
    pd.DataFrame({"name": ["FP1", "Mastoid L"], "type": ["n/a", "n/a"]}).to_csv(
        path, sep="\t", index=False
    )
    with pytest.raises(ValueError):
        classify_channels(FakeRaw(["FP1", "Mastoid L"]), path)



def test_classify_channels_accepts_verified_alternative_montage_on_common_17_sensors(tmp_path):
    # This is the cohort's one alternate 27-scalp-electrode layout. The
    # primary Cz/Pz ROI and all 17 cohort-intersection electrodes are present.
    bids = [
        "FP1", "Fz", "F3", "F7", "FC5", "FC1", "C3", "T7", "CP5", "CP1",
        "PZ", "P3", "P7", "O1", "O2", "P4", "P8", "CP6", "CP2", "CZ",
        "C4", "T8", "FC6", "FC2", "F4", "F8", "FP2",
        "Mastoid R", "Mastoid L", "HEOG R", "HEOG L", "VEOG L",
    ]
    path = tmp_path / "channels.tsv"
    pd.DataFrame({"name": bids, "type": ["n/a"] * 32}).to_csv(
        path, sep="\t", index=False
    )
    scalp, eog, mapping = classify_channels(FakeRaw(bids), path)
    assert len(scalp) == 17 and len(eog) == 3
    assert {canonical_channel(x) for x in scalp} == {canonical_channel(x) for x in SCALP}
    assert {"cz", "pz"}.issubset({canonical_channel(x) for x in scalp})
    assert "fc3" not in {canonical_channel(x) for x in scalp}
    assert canonical_channel(mapping["TP9"]) == "tp9"
    assert canonical_channel(mapping["TP10"]) == "tp10"

def test_sequence_predictors_are_exactly_aligned_to_five_formal_blocks():
    rows = []
    for block, target_category in enumerate([1, 2, 3, 4, 5], start=1):
        for trial in range(1, 41):
            physical = ((trial + block - 2) % 5) + 1
            rows.append({
                "subject": "sub-1001",
                "candidate_block_index_from_digit1_runs": block,
                "candidate_task_trial_index": trial,
                "code_digit_1": str(target_category),
                "code_digit_2": str(physical),
                "designated_target_category_index": str(target_category),
                "physical_stimulus_category_index": str(physical),
                "category_mapping_provenance": "numeric_category_indices_from_repeated_5x40_structure; literal_A_to_E_unverified",
                "designated_target_letter": "",
                "physical_stimulus_letter": "",
                "letter_mapping_provenance": "",
                "raw_event_code": f"{target_category}{physical}",
                "diagonal_code_target_status": (
                    "rare_target" if target_category == physical else "frequent_nontarget"
                ),
            })
    trials = pd.DataFrame(rows)
    result = build_sequence_predictors(trials, "sub-1001")
    assert len(result) == 200
    assert result.groupby("candidate_block_index_from_digit1_runs").size().tolist() == [40] * 5
    assert result.groupby("candidate_block_index_from_digit1_runs")["subject"].nunique().eq(1).all()
    assert set(result["physical_stimulus_category_index"].astype(str)) == {"1", "2", "3", "4", "5"}
    assert result["designated_target_letter"].eq("").all()
    assert result["physical_stimulus_letter"].eq("").all()
    assert result["letter_mapping_provenance"].eq("").all()
    assert all(np.isfinite(result[name].to_numpy(dtype=float)).all()
               for name in result.columns if name in {
                   "fixed_base_rate", "retrospective_global_shannon", "inter_event_interval", "recent_window",
                   "recursive_learning", "leaky_beta_predictive", "leaky_beta_KL",
                   "adaptive_shannon_w20", "beta_posterior_KL_flat_prior",
                   "changepoint_BoCPD_corrected", "changepoint_released_code", "fixed_uniform_surprise", "same_category_interval",
                   "immediate_repetition", "recent_window_categorical",
                   "recursive_categorical", "leaky_dirichlet_predictive",
                   "leaky_dirichlet_KL",
               })



def test_same_category_history_treats_first_trial_as_no_repetition():
    values = pd.Series([2, 2, 4, 4, pd.NA, 4], dtype="Int64")
    actual = same_category_as_previous(values)
    assert actual.tolist() == [0, 1, 0, 1, 0, 0]
    assert actual.dtype.kind in "iu"

def test_linked_mastoid_reference_is_applied_to_eeg_and_eog_equally():
    mne = pytest.importorskip("mne")
    from scripts.run_pursue_eeg_preprocessing import (
        add_bipolar_eog_channel,
        apply_linked_mastoid_reference_to_all_channels,
    )

    sfreq = 500.0
    data = np.array([
        [1.0, 3.0],   # TP9
        [3.0, 5.0],   # TP10
        [6.0, 7.0],   # FP2
        [10.0, 10.0], # VEOG_L
        [12.0, 14.0], # HEOG_R
        [8.0, 9.0],   # HEOG_L
    ]) * 1e-6
    source_data = data.copy()
    info = mne.create_info(
        ["TP9", "TP10", "FP2", "VEOG_L", "HEOG_R", "HEOG_L"],
        sfreq, ch_types=["eeg", "eeg", "eog", "eog", "eog", "eog"],
    )
    raw = mne.io.RawArray(source_data.copy(), info, verbose="ERROR")
    ref = source_data[[0, 1]].mean(axis=0)
    apply_linked_mastoid_reference_to_all_channels(raw, "TP9", "TP10")
    result = raw.get_data()
    assert np.allclose(result, source_data - ref[None, :])
    # The source VEOG derivation must be invariant to the shared offline reference.
    before_veog = source_data[3] - source_data[2]
    after_veog = result[3] - result[2]
    assert np.allclose(before_veog, after_veog)
    raw = add_bipolar_eog_channel(
        raw, anode="HEOG_R", cathode="HEOG_L", channel_name="HEOG_bipolar"
    )
    raw = add_bipolar_eog_channel(
        raw, anode="VEOG_L", cathode="FP2", channel_name="VEOG_bipolar"
    )
    assert raw.get_channel_types(picks=["HEOG_bipolar"])[0] == "eog"
    assert raw.get_channel_types(picks=["VEOG_bipolar"])[0] == "eog"
    assert "HEOG_R" in raw.ch_names and "HEOG_L" in raw.ch_names
    assert "VEOG_L" in raw.ch_names and "FP2" in raw.ch_names
    assert np.allclose(
        raw.get_data(picks=["HEOG_bipolar"])[0],
        source_data[4] - source_data[5],
    )
    assert np.allclose(
        raw.get_data(picks=["VEOG_bipolar"])[0],
        source_data[3] - source_data[2],
    )
